"""Keyless Yahoo Finance daily adjusted OHLCV ingestor mapped to Binance TRADIFI_PERPETUAL symbols.

Provides multi-cycle equity, ETF, and commodity futures daily history for cross-sectional
factor research without requiring any API key. Aligns US equities and CME commodity futures
onto a canonical UTC-midnight exchange trading date grid and preserves true Point-in-Time (PIT)
pre-IPO missingness via `align_pit_universe`.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import httpx
import polars as pl

from perp_quant.data.ingestors.binance import align_pit_universe
from perp_quant.data.schema import REQUIRED_COLUMNS

YAHOO_CHART_BASE = "https://query1.finance.yahoo.com/v8/finance/chart"

# 42 active USD-denominated Binance TRADIFI_PERPETUAL contracts mapped to Yahoo tickers.
# XPDUSDT (PA=F) is excluded due to sparse historical volume on Yahoo Finance.
DEFAULT_TRADFI_SYMBOL_MAP: dict[str, str] = {
    # Commodities (6)
    "XAUUSDT": "GC=F",
    "XAGUSDT": "SI=F",
    "CLUSDT": "CL=F",
    "BZUSDT": "BZ=F",
    "NATGASUSDT": "NG=F",
    "COPPERUSDT": "HG=F",
    # ETFs (5)
    "SPYUSDT": "SPY",
    "QQQUSDT": "QQQ",
    "IWMUSDT": "IWM",
    "EWYUSDT": "EWY",
    "EIDOUSDT": "EIDO",
    # Semiconductors & AI hardware (9)
    "NVDAUSDT": "NVDA",
    "AMDUSDT": "AMD",
    "MUUSDT": "MU",
    "INTCUSDT": "INTC",
    "AVGOUSDT": "AVGO",
    "MRVLUSDT": "MRVL",
    "TSMUSDT": "TSM",
    "SMCIUSDT": "SMCI",
    "ARMUSDT": "ARM",
    # Big Tech & Software (11)
    "AAPLUSDT": "AAPL",
    "AMZNUSDT": "AMZN",
    "GOOGLUSDT": "GOOGL",
    "METAUSDT": "META",
    "MSFTUSDT": "MSFT",
    "TSLAUSDT": "TSLA",
    "NFLXUSDT": "NFLX",
    "ORCLUSDT": "ORCL",
    "CRWDUSDT": "CRWD",
    "PANWUSDT": "PANW",
    "PLTRUSDT": "PLTR",
    # Fintech, Financials, Industrials, Energy, Healthcare & Consumer (11)
    "MSTRUSDT": "MSTR",
    "COINUSDT": "COIN",
    "HOODUSDT": "HOOD",
    "LITEUSDT": "LITE",
    "BEUSDT": "BE",
    "JPMUSDT": "JPM",
    "GSUSDT": "GS",
    "XOMUSDT": "XOM",
    "LLYUSDT": "LLY",
    "COSTUSDT": "COST",
    "BABAUSDT": "BABA",
}

# Standard contract unit multipliers to convert futures contract volume into nominal USD volume.
FUTURES_CONTRACT_MULTIPLIERS: dict[str, float] = {
    "GC=F": 100.0,
    "SI=F": 5000.0,
    "CL=F": 1000.0,
    "BZ=F": 1000.0,
    "NG=F": 10000.0,
    "HG=F": 25000.0,
}

_DEFAULT_HEADERS: dict[str, str] = {"User-Agent": "Mozilla/5.0"}
_FALLBACK_TZ = ZoneInfo("America/New_York")


def _is_valid_pos(val: object) -> bool:
    if val is None:
        return False
    try:
        f = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f) and f > 0.0


def _resolve_tz(tz_name: str | None) -> ZoneInfo:
    if not tz_name:
        return _FALLBACK_TZ
    try:
        return ZoneInfo(tz_name)
    except Exception:
        return _FALLBACK_TZ


def parse_yahoo_chart_payload(
    payload: dict[str, object],
    binance_symbol: str,
    yahoo_ticker: str,
) -> pl.DataFrame:
    """Parse Yahoo v8 chart JSON into canonical PerpPanel-compatible daily DataFrame."""
    chart = payload.get("chart")
    if not isinstance(chart, dict):
        raise ValueError(f"Malformed Yahoo chart payload for {yahoo_ticker}")
    results = chart.get("result")
    if not isinstance(results, list) or not results:
        raise ValueError(f"Empty Yahoo chart result for {yahoo_ticker}")

    res = results[0]
    meta = res.get("meta") if isinstance(res.get("meta"), dict) else {}
    tz = _resolve_tz(meta.get("exchangeTimezoneName"))

    timestamps = res.get("timestamp") or []
    indicators = res.get("indicators") or {}
    quotes = indicators.get("quote") or []
    if not quotes or not timestamps:
        return pl.DataFrame(schema={c: (pl.Int64 if c == "ts" else pl.Utf8 if c == "symbol" else pl.Boolean if c == "is_listed" else pl.Float64) for c in REQUIRED_COLUMNS})

    q = quotes[0]
    opens = q.get("open") or []
    highs = q.get("high") or []
    lows = q.get("low") or []
    closes = q.get("close") or []
    volumes = q.get("volume") or []

    adj_list = indicators.get("adjclose") or []
    adjcloses = adj_list[0].get("adjclose") if adj_list and isinstance(adj_list[0], dict) else []

    is_futures = yahoo_ticker.endswith("=F")
    multiplier = FUTURES_CONTRACT_MULTIPLIERS.get(yahoo_ticker, 1.0)

    # Map canonical UTC-midnight ms -> row dict (latest bar wins on same-day intraday duplicates)
    by_ts: dict[int, dict[str, object]] = {}
    prev_valid_vol = 0.0

    for i, raw_ts in enumerate(timestamps):
        if raw_ts is None:
            continue
        raw_close = closes[i] if i < len(closes) else None
        if not _is_valid_pos(raw_close):
            continue
        rc = float(raw_close)

        raw_adj = adjcloses[i] if i < len(adjcloses) else None
        adj_ratio = (float(raw_adj) / rc) if _is_valid_pos(raw_adj) else 1.0

        raw_open = opens[i] if i < len(opens) else None
        raw_high = highs[i] if i < len(highs) else None
        raw_low = lows[i] if i < len(lows) else None

        adj_close = rc * adj_ratio
        adj_open = (float(raw_open) * adj_ratio) if _is_valid_pos(raw_open) else adj_close
        adj_high = (float(raw_high) * adj_ratio) if _is_valid_pos(raw_high) else adj_close
        adj_low = (float(raw_low) * adj_ratio) if _is_valid_pos(raw_low) else adj_close

        eff_high = max(adj_open, adj_high, adj_low, adj_close)
        eff_low = min(adj_open, adj_high, adj_low, adj_close)

        raw_vol = volumes[i] if i < len(volumes) else None
        if _is_valid_pos(raw_vol):
            eff_vol = float(raw_vol)
            prev_valid_vol = eff_vol
        elif is_futures and prev_valid_vol > 0.0:
            # Strictly causal carry-forward for CME futures roll-day missing volume
            eff_vol = prev_valid_vol
        else:
            eff_vol = 0.0

        quote_vol = rc * eff_vol * multiplier

        local_dt = datetime.fromtimestamp(int(raw_ts), tz=tz)
        canon_ts_ms = int(
            datetime(local_dt.year, local_dt.month, local_dt.day, tzinfo=UTC).timestamp() * 1000
        )

        by_ts[canon_ts_ms] = {
            "ts": canon_ts_ms,
            "symbol": binance_symbol.upper(),
            "open": adj_open,
            "high": eff_high,
            "low": eff_low,
            "close": adj_close,
            "mark_price": adj_close,
            "mark_low": eff_low,
            "mark_high": eff_high,
            "volume": eff_vol,
            "quote_volume": quote_vol,
            "funding_rate": 0.0,
            "open_interest": 0.0,
            "basis": 0.0,
            "is_listed": True,
        }

    if not by_ts:
        return pl.DataFrame(
            schema={
                c: (
                    pl.Int64
                    if c == "ts"
                    else pl.Utf8
                    if c == "symbol"
                    else pl.Boolean
                    if c == "is_listed"
                    else pl.Float64
                )
                for c in REQUIRED_COLUMNS
            }
        )

    rows = [by_ts[k] for k in sorted(by_ts)]
    return pl.DataFrame(rows).select(REQUIRED_COLUMNS)


class YahooTradFiIngestor:
    """Fetches daily dividend/split-adjusted TradFi history from Yahoo Finance chart API."""

    def __init__(
        self,
        base_url: str = YAHOO_CHART_BASE,
        timeout: float = 20.0,
        client: httpx.Client | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client = client

    def fetch_symbol_daily(
        self,
        binance_symbol: str,
        yahoo_ticker: str,
        range_str: str = "10y",
        client: httpx.Client | None = None,
    ) -> pl.DataFrame:
        """Fetch daily adjusted OHLCV for a single symbol."""
        url = f"{self.base_url}/{yahoo_ticker}"
        params = {"range": range_str, "interval": "1d"}
        active_client = client or self._client
        if active_client is not None:
            resp = active_client.get(url, params=params, headers=_DEFAULT_HEADERS, timeout=self.timeout)
            resp.raise_for_status()
            return parse_yahoo_chart_payload(resp.json(), binance_symbol, yahoo_ticker)

        with httpx.Client(timeout=self.timeout, headers=_DEFAULT_HEADERS) as local_client:
            resp = local_client.get(url, params=params)
            resp.raise_for_status()
            return parse_yahoo_chart_payload(resp.json(), binance_symbol, yahoo_ticker)

    def fetch_universe(
        self,
        symbol_map: dict[str, str] | None = None,
        range_str: str = "10y",
        max_workers: int = 8,
        benchmark_symbol: str = "SPYUSDT",
    ) -> pl.DataFrame:
        """Fetch and PIT-align a TradFi universe, filtered to benchmark trading dates."""
        mapping = dict(symbol_map) if symbol_map is not None else dict(DEFAULT_TRADFI_SYMBOL_MAP)
        if not mapping:
            raise ValueError("symbol_map is empty")

        frames: list[pl.DataFrame] = []
        errors: list[str] = []

        def _worker(bsym: str, ysym: str) -> pl.DataFrame:
            return self.fetch_symbol_daily(bsym, ysym, range_str=range_str)

        if self._client is not None:
            for bsym, ysym in mapping.items():
                try:
                    df = self.fetch_symbol_daily(bsym, ysym, range_str=range_str, client=self._client)
                    if df.height > 0:
                        frames.append(df)
                except Exception as exc:
                    errors.append(f"{bsym}({ysym}): {exc}")
        else:
            with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
                futs = {pool.submit(_worker, bsym, ysym): (bsym, ysym) for bsym, ysym in mapping.items()}
                for fut in as_completed(futs):
                    bsym, ysym = futs[fut]
                    try:
                        df = fut.result()
                        if df.height > 0:
                            frames.append(df)
                    except Exception as exc:
                        errors.append(f"{bsym}({ysym}): {exc}")

        if errors:
            fail_ratio = len(errors) / len(mapping)
            if fail_ratio > 0.25:
                raise RuntimeError(
                    f"TradFi ingestion failed for {len(errors)}/{len(mapping)} symbols: {errors[:5]}"
                )

        aligned = align_pit_universe(frames)

        bench_upper = benchmark_symbol.upper()
        bench_ts = aligned.filter(
            (pl.col("symbol") == bench_upper) & (pl.col("is_listed") == True)  # noqa: E712
        ).select("ts")
        if bench_ts.height > 0:
            aligned = aligned.join(bench_ts, on="ts", how="inner").sort(["ts", "symbol"])

        return aligned
