"""Public REST ingestor for Hyperliquid perpetual futures (1h funding interval)."""

from __future__ import annotations

import time
from typing import Any

import httpx
import polars as pl

from perp_quant.data.schema import REQUIRED_COLUMNS

HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"

_INTERVAL_MS = {
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
}


class HyperliquidIngestor:
    """Fetches candleSnapshot, fundingHistory, and metaAndAssetCtxs from Hyperliquid /info."""

    def __init__(self, info_url: str = HYPERLIQUID_INFO_URL, timeout: float = 20.0):
        self.info_url = info_url
        self.timeout = timeout

    def _post(self, client: httpx.Client, payload: dict[str, Any]) -> Any:
        resp = client.post(self.info_url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    @staticmethod
    def _coin_name(symbol: str) -> str:
        s = symbol.upper()
        for suffix in ("-USD-PERP", "USDT", "USDC", "USD"):
            if s.endswith(suffix) and len(s) > len(suffix):
                return s[: -len(suffix)]
        return s

    def fetch_symbol(
        self,
        symbol: str,
        interval: str = "4h",
        lookback_bars: int = 500,
        end_time_ms: int | None = None,
    ) -> pl.DataFrame:
        if interval not in _INTERVAL_MS:
            raise ValueError(f"Unsupported interval: {interval}")
        coin = self._coin_name(symbol)
        step_ms = _INTERVAL_MS[interval]
        end_ms = end_time_ms if end_time_ms is not None else int(time.time() * 1000)
        start_ms = end_ms - lookback_bars * step_ms

        with httpx.Client() as client:
            candles = self._post(
                client,
                {
                    "type": "candleSnapshot",
                    "req": {
                        "coin": coin,
                        "interval": interval,
                        "startTime": start_ms,
                        "endTime": end_ms,
                    },
                },
            )
            funding = self._post(
                client,
                {
                    "type": "fundingHistory",
                    "coin": coin,
                    "startTime": start_ms,
                    "endTime": end_ms,
                },
            )
            meta_ctx = self._post(client, {"type": "metaAndAssetCtxs"})

        current_oi = 0.0
        current_premium = 0.0
        if isinstance(meta_ctx, list) and len(meta_ctx) == 2:
            universe = meta_ctx[0].get("universe", [])
            ctxs = meta_ctx[1]
            for asset, ctx in zip(universe, ctxs):
                if asset.get("name") == coin:
                    mark_px = float(ctx.get("markPx", 0.0) or 0.0)
                    current_oi = float(ctx.get("openInterest", 0.0) or 0.0) * mark_px
                    current_premium = float(ctx.get("premium", 0.0) or 0.0)
                    break

        funding_map: dict[int, float] = {}
        for fr in funding or []:
            aligned_ts = (int(fr["time"]) // step_ms) * step_ms
            funding_map[aligned_ts] = funding_map.get(aligned_ts, 0.0) + float(fr["fundingRate"])

        rows: list[dict[str, Any]] = []
        for c in candles or []:
            ts = int(c["t"])
            open_p = float(c["o"])
            high_p = float(c["h"])
            low_p = float(c["l"])
            close_p = float(c["c"])
            vol = float(c["v"])
            rows.append(
                {
                    "ts": ts,
                    "symbol": symbol,
                    "open": open_p,
                    "high": high_p,
                    "low": low_p,
                    "close": close_p,
                    "mark_price": close_p,
                    "mark_low": low_p,
                    "mark_high": high_p,
                    "volume": vol,
                    "quote_volume": vol * close_p,
                    "funding_rate": funding_map.get(ts, 0.0),
                    "open_interest": current_oi,
                    "basis": current_premium,
                    "is_listed": True,
                }
            )
        return pl.DataFrame(rows).select(REQUIRED_COLUMNS)

    def fetch_universe(
        self,
        symbols: list[str],
        interval: str = "4h",
        lookback_bars: int = 500,
    ) -> pl.DataFrame:
        frames = [self.fetch_symbol(sym, interval=interval, lookback_bars=lookback_bars) for sym in symbols]
        return pl.concat(frames).sort(["ts", "symbol"])
