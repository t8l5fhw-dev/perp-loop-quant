"""Offline unit tests for YahooTradFiIngestor and trading-day annualization."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import httpx
import polars as pl
import pytest

from perp_quant.config import load_constitution
from perp_quant.data.ingestors.tradfi import (
    FUTURES_CONTRACT_MULTIPLIERS,
    YahooTradFiIngestor,
    parse_yahoo_chart_payload,
)


def _utc_ms(y: int, m: int, d: int) -> int:
    return int(datetime(y, m, d, tzinfo=UTC).timestamp() * 1000)


def _make_payload(
    timestamps: list[int],
    opens: list[float | None],
    highs: list[float | None],
    lows: list[float | None],
    closes: list[float | None],
    volumes: list[float | None],
    adjcloses: list[float | None] | None = None,
    tz_name: str = "America/New_York",
) -> dict[str, object]:
    indicators: dict[str, object] = {
        "quote": [
            {
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": volumes,
            }
        ]
    }
    if adjcloses is not None:
        indicators["adjclose"] = [{"adjclose": adjcloses}]
    return {
        "chart": {
            "result": [
                {
                    "meta": {"exchangeTimezoneName": tz_name},
                    "timestamp": timestamps,
                    "indicators": indicators,
                }
            ]
        }
    }


def test_adjclose_scaling_and_ohlc_clamping() -> None:
    # 2024-06-07 13:30 UTC (09:30 EDT)
    ts = int(datetime(2024, 6, 7, 13, 30, tzinfo=UTC).timestamp())
    # Split-adjusted ratio = 100 / 200 = 0.5; intentionally invert high/low to test clamping
    payload = _make_payload(
        timestamps=[ts],
        opens=[198.0],
        highs=[195.0],
        lows=[205.0],
        closes=[200.0],
        volumes=[1000.0],
        adjcloses=[100.0],
    )
    df = parse_yahoo_chart_payload(payload, "NVDAUSDT", "NVDA")
    assert df.height == 1
    row = df.row(0, named=True)
    assert row["ts"] == _utc_ms(2024, 6, 7)
    assert row["symbol"] == "NVDAUSDT"
    assert row["close"] == pytest.approx(100.0)
    assert row["open"] == pytest.approx(99.0)
    assert row["high"] == pytest.approx(102.5)
    assert row["low"] == pytest.approx(97.5)
    assert row["mark_price"] == pytest.approx(100.0)
    assert row["quote_volume"] == pytest.approx(200.0 * 1000.0)
    assert row["funding_rate"] == 0.0
    assert row["is_listed"] is True


def test_futures_multiplier_and_causal_roll_volume_fallback() -> None:
    t1 = int(datetime(2024, 6, 6, 4, 0, tzinfo=UTC).timestamp())
    t2 = int(datetime(2024, 6, 7, 4, 0, tzinfo=UTC).timestamp())
    t3 = int(datetime(2024, 6, 10, 4, 0, tzinfo=UTC).timestamp())
    payload = _make_payload(
        timestamps=[t1, t2, t3],
        opens=[2300.0, 2310.0, 2320.0],
        highs=[2320.0, 2330.0, 2340.0],
        lows=[2290.0, 2300.0, 2310.0],
        closes=[2310.0, 2320.0, 2330.0],
        volumes=[500.0, 0.0, None],
        adjcloses=[2310.0, 2320.0, 2330.0],
    )
    df = parse_yahoo_chart_payload(payload, "XAUUSDT", "GC=F")
    assert df.height == 3
    mult = FUTURES_CONTRACT_MULTIPLIERS["GC=F"]
    assert df["volume"].to_list() == [500.0, 500.0, 500.0]
    assert df["quote_volume"].to_list() == pytest.approx(
        [2310.0 * 500.0 * mult, 2320.0 * 500.0 * mult, 2330.0 * 500.0 * mult]
    )


def test_pit_alignment_and_spy_calendar_filtering() -> None:
    # SPY trades Jun 6 & Jun 7 (14:30 UTC). CME GC=F also has Jun 8 (holiday/weekend) bar.
    # COIN IPOs on Jun 7 (missing on Jun 6 -> PIT is_listed=False).
    spy_payload = _make_payload(
        timestamps=[
            int(datetime(2024, 6, 6, 14, 30, tzinfo=UTC).timestamp()),
            int(datetime(2024, 6, 7, 14, 30, tzinfo=UTC).timestamp()),
        ],
        opens=[530.0, 532.0],
        highs=[533.0, 535.0],
        lows=[529.0, 531.0],
        closes=[532.0, 534.0],
        volumes=[1e7, 1e7],
        adjcloses=[532.0, 534.0],
    )
    gc_payload = _make_payload(
        timestamps=[
            int(datetime(2024, 6, 6, 5, 0, tzinfo=UTC).timestamp()),
            int(datetime(2024, 6, 7, 5, 0, tzinfo=UTC).timestamp()),
            int(datetime(2024, 6, 8, 5, 0, tzinfo=UTC).timestamp()),
        ],
        opens=[2300.0, 2310.0, 2315.0],
        highs=[2320.0, 2325.0, 2320.0],
        lows=[2295.0, 2305.0, 2310.0],
        closes=[2310.0, 2315.0, 2318.0],
        volumes=[1000.0, 1200.0, 100.0],
        adjcloses=[2310.0, 2315.0, 2318.0],
    )
    coin_payload = _make_payload(
        timestamps=[int(datetime(2024, 6, 7, 14, 30, tzinfo=UTC).timestamp())],
        opens=[240.0],
        highs=[245.0],
        lows=[238.0],
        closes=[242.0],
        volumes=[5e6],
        adjcloses=[242.0],
    )
    responses = {"SPY": spy_payload, "GC=F": gc_payload, "COIN": coin_payload}

    def handler(request: httpx.Request) -> httpx.Response:
        ticker = request.url.path.rsplit("/", 1)[-1]
        if ticker in responses:
            return httpx.Response(200, text=json.dumps(responses[ticker]))
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        ingestor = YahooTradFiIngestor(client=client)
        df = ingestor.fetch_universe(
            symbol_map={"SPYUSDT": "SPY", "XAUUSDT": "GC=F", "COINUSDT": "COIN"},
            range_str="10y",
            benchmark_symbol="SPYUSDT",
        )

    # CME-only Jun 8 date must be dropped
    unique_ts = df["ts"].unique().sort().to_list()
    assert unique_ts == [_utc_ms(2024, 6, 6), _utc_ms(2024, 6, 7)]
    assert df.height == 6

    coin_jun6 = df.filter((pl.col("symbol") == "COINUSDT") & (pl.col("ts") == _utc_ms(2024, 6, 6))).row(
        0, named=True
    )
    coin_jun7 = df.filter((pl.col("symbol") == "COINUSDT") & (pl.col("ts") == _utc_ms(2024, 6, 7))).row(
        0, named=True
    )
    assert coin_jun6["is_listed"] is False
    assert coin_jun7["is_listed"] is True


def test_trading_days_per_year_constitution() -> None:
    daily_const = load_constitution("config/prereg_tradfi_daily.yaml")
    assert daily_const.bar_interval == "1d"
    assert daily_const.trading_days_per_year == 252
    assert daily_const.bars_per_year == 252
    assert daily_const.universe.btc_symbol == "SPYUSDT"

    # Existing 24/7 crypto config must stay unchanged
    crypto_const = load_constitution("config/prereg_multi_asset.yaml")
    assert crypto_const.trading_days_per_year is None
    assert crypto_const.bars_per_year == 365 * 6
