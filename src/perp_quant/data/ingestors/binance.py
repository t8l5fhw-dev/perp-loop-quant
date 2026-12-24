"""Public REST ingestor for Binance USD-M Perpetual Futures (no API key required)."""

from __future__ import annotations

from typing import Any

import httpx
import polars as pl

from perp_quant.data.schema import REQUIRED_COLUMNS

BINANCE_FAPI_BASE = "https://fapi.binance.com"

_INTERVAL_MS = {
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
}


class BinanceFuturesIngestor:
    """Fetches klines, mark price klines, funding rates, and open interest from Binance public API."""

    def __init__(self, base_url: str = BINANCE_FAPI_BASE, timeout: float = 20.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _get(self, client: httpx.Client, path: str, params: dict[str, Any] | None = None) -> Any:
        resp = client.get(f"{self.base_url}{path}", params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def fetch_exchange_symbols(self, quote_asset: str = "USDT") -> list[str]:
        with httpx.Client() as client:
            info = self._get(client, "/fapi/v1/exchangeInfo")
        return [
            s["symbol"]
            for s in info.get("symbols", [])
            if s.get("contractType") == "PERPETUAL"
            and s.get("quoteAsset") == quote_asset
            and s.get("status") == "TRADING"
        ]

    def fetch_symbol(
        self,
        symbol: str,
        interval: str = "4h",
        limit: int = 500,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
    ) -> pl.DataFrame:
        if interval not in _INTERVAL_MS:
            raise ValueError(f"Unsupported interval: {interval}")
        params: dict[str, Any] = {"symbol": symbol, "interval": interval, "limit": limit}
        if start_time_ms is not None:
            params["startTime"] = start_time_ms
        if end_time_ms is not None:
            params["endTime"] = end_time_ms

        with httpx.Client() as client:
            klines = self._get(client, "/fapi/v1/klines", params)
            mark_klines = self._get(client, "/fapi/v1/markPriceKlines", params)
            funding_params: dict[str, Any] = {"symbol": symbol, "limit": min(limit, 1000)}
            if start_time_ms is not None:
                funding_params["startTime"] = start_time_ms
            if end_time_ms is not None:
                funding_params["endTime"] = end_time_ms
            funding = self._get(client, "/fapi/v1/fundingRate", funding_params)

            oi_map: dict[int, float] = {}
            try:
                oi_period = interval if interval in {"15m", "1h", "4h", "1d"} else "4h"
                oi_raw = self._get(
                    client,
                    "/futures/data/openInterestHist",
                    {"symbol": symbol, "period": oi_period, "limit": min(limit, 500)},
                )
                for row in oi_raw:
                    oi_map[int(row["timestamp"])] = float(row["sumOpenInterestValue"])
            except httpx.HTTPError:
                oi_map = {}

        mark_map: dict[int, tuple[float, float, float]] = {}
        for mk in mark_klines:
            ts = int(mk[0])
            mark_map[ts] = (float(mk[2]), float(mk[3]), float(mk[4]))  # high, low, close

        funding_map: dict[int, float] = {}
        step_ms = _INTERVAL_MS[interval]
        for fr in funding:
            # Align fundingTime to enclosing bar open timestamp
            raw_ts = int(fr["fundingTime"])
            aligned_ts = (raw_ts // step_ms) * step_ms
            funding_map[aligned_ts] = funding_map.get(aligned_ts, 0.0) + float(fr["fundingRate"])

        rows: list[dict[str, Any]] = []
        last_oi = 0.0
        for k in klines:
            ts = int(k[0])
            open_p = float(k[1])
            high_p = float(k[2])
            low_p = float(k[3])
            close_p = float(k[4])
            vol = float(k[5])
            qvol = float(k[7])
            m_high, m_low, m_close = mark_map.get(ts, (high_p, low_p, close_p))
            if ts in oi_map:
                last_oi = oi_map[ts]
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
                    "funding_rate": funding_map.get(ts, 0.0),
                    "open_interest": last_oi,
                    "basis": basis,
                    "is_listed": True,
                }
            )
        return pl.DataFrame(rows).select(REQUIRED_COLUMNS)

    def fetch_universe(
        self,
        symbols: list[str],
        interval: str = "4h",
        limit: int = 500,
    ) -> pl.DataFrame:
        frames = [self.fetch_symbol(sym, interval=interval, limit=limit) for sym in symbols]
        return pl.concat(frames).sort(["ts", "symbol"])
