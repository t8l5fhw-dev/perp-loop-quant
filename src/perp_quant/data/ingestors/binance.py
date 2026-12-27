"""Dual-source public ingestor for Binance USD-M Perpetual Futures (Vision archives + paginated REST).

No API key is required for public historical data.
Supports:
  1. Monthly Binance Vision ZIP archives (resumable disk cache, headered & headerless CSV parsing,
     graceful HTTP 404 handling for pre-listing / delisted symbol-months).
  2. Paginated public REST API (klines, markPriceKlines, fundingRate, optional recent openInterestHist).
  3. True Point-in-Time (PIT) universe alignment over the union timestamp grid without survivorship bias.
"""

from __future__ import annotations

import csv
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl

from perp_quant.data.schema import REQUIRED_COLUMNS

BINANCE_FAPI_BASE = "https://fapi.binance.com"
BINANCE_VISION_BASE = "https://data.binance.vision/data/futures/um/monthly"

DEFAULT_BINANCE_UNIVERSE: list[str] = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "SUIUSDT",
    "LTCUSDT",
    "DOTUSDT",
    "UNIUSDT",
    "AAVEUSDT",
    "ARBUSDT",
    "OPUSDT",
]

EXTENDED_BINANCE_UNIVERSE: list[str] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "SUIUSDT",
    "LTCUSDT", "DOTUSDT", "UNIUSDT", "AAVEUSDT", "ARBUSDT",
    "OPUSDT", "NEARUSDT", "APTUSDT", "FILUSDT", "ATOMUSDT",
    "INJUSDT", "BCHUSDT", "ETCUSDT", "XLMUSDT", "TRXUSDT",
    "HBARUSDT", "ICPUSDT", "CRVUSDT", "LDOUSDT", "TIAUSDT",
]

EXCLUDED_STABLECOIN_BASES: frozenset[str] = frozenset(
    {"USDC", "FDUSD", "BUSD", "TUSD", "USDP", "DAI", "USDE", "EUR", "AEUR", "USTC"}
)

EXCLUDED_TRADFI_BASES: frozenset[str] = frozenset(
    {
        # Leveraged & inverse ETFs (compounding decay / mirror exposure)
        "SOXL", "SOXS", "TQQQ", "SQQQ", "KORU", "SNXX", "MUU",
        "NVDL", "NVD", "NVDD", "NVDX", "NVDU",
        "MSTU", "MSTX", "MSTZ", "TSLL", "TSLQ", "TSLZ",
        "CONL", "SPXL", "SPXS", "UPRO", "SPXU",
        "UVXY", "SVXY", "LABU", "LABD", "FNGU", "FNGD",
        "TMF", "TMV", "BOIL", "KOLD", "AGQ", "ZSL", "UGL", "GLL",
        "YINN", "YANG",
        # Duplicate issuer ticker (SKHYNIX is the primary deeper contract)
        "SKHY",
    }
)

# Note: Binance Futures API spells TradFi perpetuals as "TRADIFI_PERPETUAL".
PERPETUAL_CONTRACT_TYPES: dict[str, tuple[str, ...]] = {
    "crypto": ("PERPETUAL",),
    "tradfi": ("TRADIFI_PERPETUAL",),
    "all": ("PERPETUAL", "TRADIFI_PERPETUAL"),
}

INTERVAL_MS: dict[str, int] = {
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
}


def iter_months(start_month: str, end_month: str) -> list[str]:
    """Generate inclusive YYYY-MM list between start_month and end_month."""
    sy, sm = map(int, start_month.split("-"))
    ey, em = map(int, end_month.split("-"))
    if (sy, sm) > (ey, em):
        raise ValueError(f"start_month {start_month} must be <= end_month {end_month}")
    out: list[str] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def month_bounds_ms(year_month: str) -> tuple[int, int]:
    """Return inclusive [start_ms, end_ms] UTC bounds for a YYYY-MM month."""
    y, m = map(int, year_month.split("-"))
    start = datetime(y, m, 1, tzinfo=UTC)
    if m == 12:
        nxt = datetime(y + 1, 1, 1, tzinfo=UTC)
    else:
        nxt = datetime(y, m + 1, 1, tzinfo=UTC)
    return int(start.timestamp() * 1000), int(nxt.timestamp() * 1000) - 1


def parse_kline_csv(raw_csv: str) -> dict[int, tuple[float, float, float, float, float, float]]:
    """Parse Binance Vision kline/markPriceKline CSV (handles both headered and headerless files).

    Returns mapping: open_time_ms -> (open, high, low, close, volume, quote_volume).
    """
    out: dict[int, tuple[float, float, float, float, float, float]] = {}
    reader = csv.reader(io.StringIO(raw_csv))
    for row in reader:
        if not row or not row[0].strip():
            continue
        first = row[0].strip()
        if not first.isdigit():
            # Header row
            continue
        if len(row) < 8:
            continue
        ts = int(first)
        out[ts] = (
            float(row[1]),
            float(row[2]),
            float(row[3]),
            float(row[4]),
            float(row[5]),
            float(row[7]),
        )
    return out


def parse_funding_csv(raw_csv: str, step_ms: int) -> dict[int, float]:
    """Parse Binance Vision fundingRate CSV (handles both headered and headerless files).

    Snaps calc_time to the enclosing bar open timestamp.
    """
    out: dict[int, float] = {}
    reader = csv.reader(io.StringIO(raw_csv))
    for row in reader:
        if not row or not row[0].strip():
            continue
        first = row[0].strip()
        if not first.isdigit():
            continue
        if len(row) < 3:
            continue
        raw_ts = int(first)
        aligned_ts = (raw_ts // step_ms) * step_ms
        out[aligned_ts] = out.get(aligned_ts, 0.0) + float(row[2])
    return out


def align_pit_universe(frames: list[pl.DataFrame]) -> pl.DataFrame:
    """Align per-symbol frames onto the union timestamp grid with true PIT missing markers.

    For any (ts, symbol) where a symbol had no bar (pre-listing or delisted), inserts:
      is_listed=False, open/high/low/close/mark_*=NaN, volume/quote_volume/funding_rate/open_interest/basis=0.0.
    """
    non_empty = [f for f in frames if f.height > 0]
    if not non_empty:
        raise ValueError("No market data rows fetched for any symbol.")
    combined = pl.concat(non_empty)
    ts_grid = combined.select("ts").unique().sort("ts")
    sym_grid = combined.select("symbol").unique().sort("symbol")
    full_grid = ts_grid.join(sym_grid, how="cross")

    aligned = (
        full_grid.join(combined, on=["ts", "symbol"], how="left")
        .with_columns(
            pl.col("is_listed").fill_null(False).alias("is_listed"),
            pl.col("open").fill_null(float("nan")).alias("open"),
            pl.col("high").fill_null(float("nan")).alias("high"),
            pl.col("low").fill_null(float("nan")).alias("low"),
            pl.col("close").fill_null(float("nan")).alias("close"),
            pl.col("mark_price").fill_null(float("nan")).alias("mark_price"),
            pl.col("mark_low").fill_null(float("nan")).alias("mark_low"),
            pl.col("mark_high").fill_null(float("nan")).alias("mark_high"),
            pl.col("volume").fill_null(0.0).alias("volume"),
            pl.col("quote_volume").fill_null(0.0).alias("quote_volume"),
            pl.col("funding_rate").fill_null(0.0).alias("funding_rate"),
            pl.col("open_interest").fill_null(0.0).alias("open_interest"),
            pl.col("basis").fill_null(0.0).alias("basis"),
        )
        .select(REQUIRED_COLUMNS)
        .sort(["ts", "symbol"])
    )
    return aligned


def _apply_rank_hysteresis(
    ranked_syms: list[str],
    top_n: int,
    incumbents: list[str] | None,
    hysteresis_buffer: int,
) -> list[str]:
    if not incumbents or hysteresis_buffer <= 0:
        return ranked_syms[:top_n]
    keep_limit = top_n + hysteresis_buffer
    inc_set = {s.upper() for s in incumbents}
    rank_map = {sym: idx + 1 for idx, sym in enumerate(ranked_syms)}
    kept = [sym for sym in ranked_syms[:keep_limit] if sym in inc_set][:top_n]
    kept_set = set(kept)
    needed = top_n - len(kept)
    additions = [sym for sym in ranked_syms if sym not in kept_set][:needed]
    selected = kept + additions
    selected.sort(key=lambda sym: rank_map[sym])
    return selected


class BinanceFuturesIngestor:
    """Fetches Binance USD-M Perpetual Futures data via Vision archives and/or paginated REST API."""

    def __init__(
        self,
        base_url: str = BINANCE_FAPI_BASE,
        vision_base_url: str = BINANCE_VISION_BASE,
        timeout: float = 25.0,
        client: httpx.Client | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.vision_base_url = vision_base_url.rstrip("/")
        self.timeout = timeout
        self._client = client

    def _get_json(self, client: httpx.Client, path: str, params: dict[str, Any] | None = None) -> Any:
        resp = client.get(f"{self.base_url}{path}", params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def _download_vision_csv(
        self,
        client: httpx.Client,
        rel_path: str,
        cache_dir: Path | None = None,
    ) -> str | None:
        """Download a Vision monthly ZIP archive (with optional disk cache). Returns None on HTTP 404."""
        cache_file = (cache_dir / rel_path) if cache_dir is not None else None
        raw_bytes: bytes | None = None

        if cache_file is not None and cache_file.exists():
            raw_bytes = cache_file.read_bytes()
        else:
            url = f"{self.vision_base_url}/{rel_path}"
            resp = client.get(url, timeout=self.timeout)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            raw_bytes = resp.content
            if cache_file is not None:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_bytes(raw_bytes)

        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            names = [n for n in zf.namelist() if n.endswith(".csv")]
            if not names:
                return None
            return zf.read(names[0]).decode("utf-8")

    def _client_ctx(self) -> tuple[httpx.Client, bool]:
        if self._client is not None:
            return self._client, False
        return httpx.Client(), True

    def fetch_exchange_symbols(self, quote_asset: str = "USDT", asset_class: str = "crypto") -> list[str]:
        if asset_class not in PERPETUAL_CONTRACT_TYPES:
            raise ValueError(f"Unsupported asset_class: {asset_class}")
        allowed = PERPETUAL_CONTRACT_TYPES[asset_class]
        client, owns = self._client_ctx()
        try:
            info = self._get_json(client, "/fapi/v1/exchangeInfo")
        finally:
            if owns:
                client.close()
        return [
            s["symbol"]
            for s in info.get("symbols", [])
            if s.get("contractType") in allowed
            and s.get("quoteAsset") == quote_asset
            and s.get("status") == "TRADING"
        ]

    def fetch_top_volume_symbols(
        self,
        top_n: int = 30,
        min_24h_quote_volume_usd: float = 5_000_000.0,
        min_age_ms: int = 0,
        quote_asset: str = "USDT",
        exclude_bases: frozenset[str] | None = None,
        volume_window_days: int = 14,
        incumbents: list[str] | None = None,
        hysteresis_buffer: int = 5,
        max_workers: int = 10,
        asset_class: str = "crypto",
    ) -> list[str]:
        """Select top-N liquid active perpetual symbols by rolling median daily volume with rank hysteresis."""
        if top_n < 1:
            raise ValueError(f"top_n must be >= 1, got {top_n}")
        if asset_class not in PERPETUAL_CONTRACT_TYPES:
            raise ValueError(f"Unsupported asset_class: {asset_class}")
        allowed_contracts = PERPETUAL_CONTRACT_TYPES[asset_class]
        if exclude_bases is None:
            effective_exclude = (
                EXCLUDED_STABLECOIN_BASES | EXCLUDED_TRADFI_BASES
                if asset_class in ("tradfi", "all")
                else EXCLUDED_STABLECOIN_BASES
            )
        else:
            effective_exclude = exclude_bases
        client, owns = self._client_ctx()
        try:
            info = self._get_json(client, "/fapi/v1/exchangeInfo")
            tickers = self._get_json(client, "/fapi/v1/ticker/24hr")

            ref_ms = int(info.get("serverTime") or int(datetime.now(UTC).timestamp() * 1000))
            eligible: set[str] = set()
            for s in info.get("symbols", []):
                if (
                    s.get("contractType") not in allowed_contracts
                    or s.get("quoteAsset") != quote_asset
                    or s.get("status") != "TRADING"
                ):
                    continue
                sym = str(s.get("symbol", ""))
                if not (sym.isascii() and sym.isalnum()):
                    continue
                if str(s.get("baseAsset", "")).upper() in effective_exclude:
                    continue
                if min_age_ms > 0:
                    onboard = int(s.get("onboardDate", 0) or 0)
                    if onboard > 0 and (ref_ms - onboard) < min_age_ms:
                        continue
                eligible.add(sym)

            # Weekend sessions for TradFi perps have lower 24h volume than weekday medians.
            pre_min_qv = (
                min(min_24h_quote_volume_usd, 1_000_000.0)
                if (volume_window_days > 1 and asset_class in ("tradfi", "all"))
                else min_24h_quote_volume_usd
            )
            ranked_24h: list[tuple[float, str]] = []
            for t in tickers:
                sym = str(t.get("symbol", ""))
                if sym not in eligible:
                    continue
                qv = float(t.get("quoteVolume", 0.0) or 0.0)
                if qv >= pre_min_qv:
                    ranked_24h.append((qv, sym))

            ranked_24h.sort(key=lambda item: (-item[0], item[1]))
            if volume_window_days <= 1:
                return _apply_rank_hysteresis(
                    [sym for _, sym in ranked_24h],
                    top_n=top_n,
                    incumbents=incumbents,
                    hysteresis_buffer=hysteresis_buffer,
                )

            pool_size = max(top_n * 3, top_n + hysteresis_buffer + 30, 90)
            cand_syms: list[str] = [sym for _, sym in ranked_24h[:pool_size]]
            seen = set(cand_syms)
            if incumbents:
                for raw in incumbents:
                    sym = raw.upper()
                    if sym in eligible and sym not in seen:
                        cand_syms.append(sym)
                        seen.add(sym)

            limit = min(volume_window_days + 2, 100)
            min_closed = min(volume_window_days, 7)

            def _score_symbol(http_client: httpx.Client, sym: str) -> tuple[float, str] | None:
                rows = self._get_json(
                    http_client,
                    "/fapi/v1/klines",
                    {"symbol": sym, "interval": "1d", "limit": limit},
                )
                closed = [row for row in rows if int(row[0]) + 86_400_000 <= ref_ms][-volume_window_days:]
                if len(closed) < min_closed:
                    return None
                med_qv = float(np.median([float(row[7]) for row in closed]))
                if med_qv < min_24h_quote_volume_usd:
                    return None
                return (med_qv, sym)

            scored: list[tuple[float, str]] = []
            if self._client is not None or max_workers <= 1 or len(cand_syms) <= 1:
                for sym in cand_syms:
                    res = _score_symbol(client, sym)
                    if res is not None:
                        scored.append(res)
            else:
                limits = httpx.Limits(
                    max_connections=max_workers + 4,
                    max_keepalive_connections=max_workers,
                )
                with httpx.Client(timeout=self.timeout, limits=limits) as pooled:
                    with ThreadPoolExecutor(max_workers=max_workers) as pool:
                        futs = [pool.submit(_score_symbol, pooled, sym) for sym in cand_syms]
                        for fut in as_completed(futs):
                            res = fut.result()
                            if res is not None:
                                scored.append(res)
        finally:
            if owns:
                client.close()

        scored.sort(key=lambda item: (-item[0], item[1]))
        ranked_syms = [sym for _, sym in scored]
        return _apply_rank_hysteresis(
            ranked_syms,
            top_n=top_n,
            incumbents=incumbents,
            hysteresis_buffer=hysteresis_buffer,
        )

    def fetch_multi_asset_universe(
        self,
        tradfi_n: int = 20,
        crypto_n: int = 10,
        min_24h_quote_volume_usd: float = 2_000_000.0,
        min_age_ms: int = 0,
        volume_window_days: int = 14,
        incumbent_tradfi: list[str] | None = None,
        incumbent_crypto: list[str] | None = None,
        hysteresis_buffer: int = 5,
        max_workers: int = 10,
    ) -> tuple[list[str], dict[str, str]]:
        """Fetch top liquid TradFi (equity/ETF/commodity) and Crypto perpetual sleeves separately."""
        tradfi_syms: list[str] = []
        crypto_syms: list[str] = []
        if tradfi_n > 0:
            tradfi_syms = self.fetch_top_volume_symbols(
                top_n=tradfi_n,
                min_24h_quote_volume_usd=min_24h_quote_volume_usd,
                min_age_ms=min_age_ms,
                volume_window_days=volume_window_days,
                incumbents=incumbent_tradfi,
                hysteresis_buffer=hysteresis_buffer,
                max_workers=max_workers,
                asset_class="tradfi",
            )
        if crypto_n > 0:
            crypto_syms = self.fetch_top_volume_symbols(
                top_n=crypto_n,
                min_24h_quote_volume_usd=min_24h_quote_volume_usd,
                min_age_ms=min_age_ms,
                volume_window_days=volume_window_days,
                incumbents=incumbent_crypto,
                hysteresis_buffer=hysteresis_buffer,
                max_workers=max_workers,
                asset_class="crypto",
            )
        asset_classes = {
            **{s: "tradfi" for s in tradfi_syms},
            **{s: "crypto" for s in crypto_syms},
        }
        return tradfi_syms + crypto_syms, asset_classes

    # ---------------- Paginated REST API methods ----------------

    def fetch_klines_paginated(
        self,
        symbol: str,
        interval: str,
        start_ms: int,
        end_ms: int,
        endpoint: str = "/fapi/v1/klines",
        limit: int = 1500,
    ) -> dict[int, tuple[float, float, float, float, float, float]]:
        step_ms = INTERVAL_MS[interval]
        cursor = int(start_ms)
        out: dict[int, tuple[float, float, float, float, float, float]] = {}
        client, owns = self._client_ctx()
        try:
            while cursor <= end_ms:
                rows = self._get_json(
                    client,
                    endpoint,
                    {
                        "symbol": symbol,
                        "interval": interval,
                        "startTime": cursor,
                        "endTime": end_ms,
                        "limit": limit,
                    },
                )
                if not rows:
                    break
                for k in rows:
                    ts = int(k[0])
                    out[ts] = (
                        float(k[1]),
                        float(k[2]),
                        float(k[3]),
                        float(k[4]),
                        float(k[5]),
                        float(k[7]),
                    )
                last_ts = int(rows[-1][0])
                next_cursor = last_ts + step_ms
                if next_cursor <= cursor or len(rows) < limit:
                    break
                cursor = next_cursor
        finally:
            if owns:
                client.close()
        return out

    def fetch_mark_klines_paginated(
        self,
        symbol: str,
        interval: str,
        start_ms: int,
        end_ms: int,
        limit: int = 1500,
    ) -> dict[int, tuple[float, float, float, float, float, float]]:
        return self.fetch_klines_paginated(
            symbol=symbol,
            interval=interval,
            start_ms=start_ms,
            end_ms=end_ms,
            endpoint="/fapi/v1/markPriceKlines",
            limit=limit,
        )

    def fetch_funding_paginated(
        self,
        symbol: str,
        interval: str,
        start_ms: int,
        end_ms: int,
        limit: int = 1000,
    ) -> dict[int, float]:
        step_ms = INTERVAL_MS[interval]
        cursor = int(start_ms)
        out: dict[int, float] = {}
        client, owns = self._client_ctx()
        try:
            while cursor <= end_ms:
                rows = self._get_json(
                    client,
                    "/fapi/v1/fundingRate",
                    {
                        "symbol": symbol,
                        "startTime": cursor,
                        "endTime": end_ms,
                        "limit": limit,
                    },
                )
                if not rows:
                    break
                for fr in rows:
                    raw_ts = int(fr["fundingTime"])
                    aligned = (raw_ts // step_ms) * step_ms
                    out[aligned] = out.get(aligned, 0.0) + float(fr["fundingRate"])
                last_ts = int(rows[-1]["fundingTime"])
                next_cursor = last_ts + 1
                if next_cursor <= cursor or len(rows) < limit:
                    break
                cursor = next_cursor
        finally:
            if owns:
                client.close()
        return out

    def _fetch_recent_oi(
        self,
        client: httpx.Client,
        symbol: str,
        interval: str,
        limit: int = 500,
    ) -> dict[int, float]:
        oi_map: dict[int, float] = {}
        try:
            oi_period = interval if interval in INTERVAL_MS else "4h"
            rows = self._get_json(
                client,
                "/futures/data/openInterestHist",
                {"symbol": symbol, "period": oi_period, "limit": min(limit, 500)},
            )
            for row in rows or []:
                oi_map[int(row["timestamp"])] = float(row["sumOpenInterestValue"])
        except httpx.HTTPError:
            return {}
        return oi_map

    def _build_symbol_frame(
        self,
        symbol: str,
        klines: dict[int, tuple[float, float, float, float, float, float]],
        mark_klines: dict[int, tuple[float, float, float, float, float, float]],
        funding: dict[int, float],
        oi_map: dict[int, float] | None = None,
    ) -> pl.DataFrame:
        if not klines:
            return pl.DataFrame(schema={c: pl.Float64 for c in REQUIRED_COLUMNS}).with_columns(
                pl.col("ts").cast(pl.Int64),
                pl.col("symbol").cast(pl.Utf8),
                pl.col("is_listed").cast(pl.Boolean),
            )
        oi_src = oi_map or {}
        last_oi = 0.0
        rows: list[dict[str, Any]] = []
        for ts in sorted(klines.keys()):
            open_p, high_p, low_p, close_p, vol, qvol = klines[ts]
            mk = mark_klines.get(ts)
            if mk is not None:
                m_high, m_low, m_close = mk[1], mk[2], mk[3]
            else:
                m_high, m_low, m_close = high_p, low_p, close_p
            if ts in oi_src:
                last_oi = oi_src[ts]
            basis = (close_p - m_close) / m_close if m_close > 0 else 0.0
            rows.append(
                {
                    "ts": ts,
                    "symbol": symbol,
                    "open": open_p,
                    "high": high_p,
                    "low": low_p,
                    "close": close_p,
                    "mark_price": m_close,
                    "mark_low": m_low,
                    "mark_high": m_high,
                    "volume": vol,
                    "quote_volume": qvol,
                    "funding_rate": funding.get(ts, 0.0),
                    "open_interest": last_oi,
                    "basis": basis,
                    "is_listed": True,
                }
            )
        return pl.DataFrame(rows).select(REQUIRED_COLUMNS)

    def fetch_symbol(
        self,
        symbol: str,
        interval: str = "4h",
        limit: int = 500,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
    ) -> pl.DataFrame:
        """Fetch recent symbol history via Binance public REST API."""
        if interval not in INTERVAL_MS:
            raise ValueError(f"Unsupported interval: {interval}")
        client, owns = self._client_ctx()
        try:
            if start_time_ms is not None and end_time_ms is not None:
                klines = self.fetch_klines_paginated(symbol, interval, start_time_ms, end_time_ms)
                mark_klines = self.fetch_mark_klines_paginated(symbol, interval, start_time_ms, end_time_ms)
                funding = self.fetch_funding_paginated(symbol, interval, start_time_ms, end_time_ms)
            else:
                params: dict[str, Any] = {"symbol": symbol, "interval": interval, "limit": limit}
                k_raw = self._get_json(client, "/fapi/v1/klines", params)
                mk_raw = self._get_json(client, "/fapi/v1/markPriceKlines", params)
                klines = {
                    int(k[0]): (float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]), float(k[7]))
                    for k in k_raw
                }
                mark_klines = {
                    int(k[0]): (float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5]), float(k[7]))
                    for k in mk_raw
                }
                fr_raw = self._get_json(client, "/fapi/v1/fundingRate", {"symbol": symbol, "limit": min(limit, 1000)})
                step_ms = INTERVAL_MS[interval]
                funding: dict[int, float] = {}
                for fr in fr_raw:
                    aligned = (int(fr["fundingTime"]) // step_ms) * step_ms
                    funding[aligned] = funding.get(aligned, 0.0) + float(fr["fundingRate"])

            oi_map = self._fetch_recent_oi(client, symbol, interval, limit=limit)
        finally:
            if owns:
                client.close()
        return self._build_symbol_frame(symbol, klines, mark_klines, funding, oi_map)

    def fetch_symbol_history_range(
        self,
        symbol: str,
        interval: str,
        start_month: str,
        end_month: str,
        include_rest_tail: bool = True,
        cache_dir: Path | str | None = None,
    ) -> pl.DataFrame:
        """Fetch multi-month history for one symbol via Binance Vision archives + optional REST tail."""
        if interval not in INTERVAL_MS:
            raise ValueError(f"Unsupported interval: {interval}")
        step_ms = INTERVAL_MS[interval]
        cdir = Path(cache_dir) if cache_dir is not None else None
        months = iter_months(start_month, end_month)

        klines: dict[int, tuple[float, float, float, float, float, float]] = {}
        mark_klines: dict[int, tuple[float, float, float, float, float, float]] = {}
        funding: dict[int, float] = {}

        client, owns = self._client_ctx()
        try:
            for ym in months:
                k_csv = self._download_vision_csv(
                    client, f"klines/{symbol}/{interval}/{symbol}-{interval}-{ym}.zip", cdir
                )
                if k_csv is None:
                    # Symbol was likely not yet listed (or already delisted) in this month
                    continue
                klines.update(parse_kline_csv(k_csv))

                mk_csv = self._download_vision_csv(
                    client, f"markPriceKlines/{symbol}/{interval}/{symbol}-{interval}-{ym}.zip", cdir
                )
                if mk_csv is not None:
                    mark_klines.update(parse_kline_csv(mk_csv))

                fr_csv = self._download_vision_csv(
                    client, f"fundingRate/{symbol}/{symbol}-fundingRate-{ym}.zip", cdir
                )
                if fr_csv is not None:
                    for ts, rate in parse_funding_csv(fr_csv, step_ms).items():
                        funding[ts] = funding.get(ts, 0.0) + rate

            if include_rest_tail and months:
                _, end_ms = month_bounds_ms(months[-1])
                now_ms = int(datetime.now(UTC).timestamp() * 1000)
                tail_end = min(end_ms, now_ms)
                if klines:
                    last_ts = max(klines.keys())
                    if last_ts + step_ms <= tail_end:
                        klines.update(
                            self.fetch_klines_paginated(symbol, interval, last_ts + step_ms, tail_end)
                        )
                        mark_klines.update(
                            self.fetch_mark_klines_paginated(symbol, interval, last_ts + step_ms, tail_end)
                        )
                        for ts, rate in self.fetch_funding_paginated(
                            symbol, interval, last_ts + step_ms, tail_end
                        ).items():
                            funding[ts] = funding.get(ts, 0.0) + rate
            oi_map = self._fetch_recent_oi(client, symbol, interval, limit=500) if include_rest_tail else {}
        finally:
            if owns:
                client.close()

        return self._build_symbol_frame(symbol, klines, mark_klines, funding, oi_map)

    def fetch_history_range(
        self,
        symbols: list[str],
        interval: str = "4h",
        start_month: str = "2024-06",
        end_month: str = "2025-11",
        include_rest_tail: bool = True,
        cache_dir: Path | str | None = None,
        max_workers: int = 6,
    ) -> pl.DataFrame:
        """Fetch multi-month history concurrently for a symbol universe with full PIT alignment."""
        frames: list[pl.DataFrame] = []
        if self._client is not None or max_workers <= 1 or len(symbols) <= 1:
            for sym in symbols:
                frames.append(
                    self.fetch_symbol_history_range(
                        sym,
                        interval=interval,
                        start_month=start_month,
                        end_month=end_month,
                        include_rest_tail=include_rest_tail,
                        cache_dir=cache_dir,
                    )
                )
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = {
                    pool.submit(
                        self.fetch_symbol_history_range,
                        sym,
                        interval,
                        start_month,
                        end_month,
                        include_rest_tail,
                        cache_dir,
                    ): sym
                    for sym in symbols
                }
                for fut in as_completed(futs):
                    frames.append(fut.result())

        return align_pit_universe(frames)

    def fetch_universe(
        self,
        symbols: list[str],
        interval: str = "4h",
        limit: int = 500,
        max_workers: int = 8,
    ) -> pl.DataFrame:
        if self._client is not None or max_workers <= 1 or len(symbols) <= 1:
            frames = [self.fetch_symbol(sym, interval=interval, limit=limit) for sym in symbols]
        else:
            frames = []
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(self.fetch_symbol, sym, interval, limit) for sym in symbols]
                for fut in as_completed(futs):
                    frames.append(fut.result())
        return align_pit_universe(frames)
