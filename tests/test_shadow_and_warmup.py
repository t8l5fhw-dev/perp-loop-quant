"""Offline tests for DSL warmup sizing, strategy REST warmup, and Mainnet Shadow Mode."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from perp_quant.config import load_constitution, load_venue
from perp_quant.data.ingestors.binance import BinanceFuturesIngestor
from perp_quant.data.schema import PerpPanel
from perp_quant.data.synthetic import generate_synthetic_perp_dataset
from perp_quant.dsl.validator import required_warmup_bars
from perp_quant.nautilus.strategy import CrossSectionalPerpConfig, CrossSectionalPerpStrategy
from perp_quant.shadow.runner import (
    BinancePublicBookClient,
    MainnetShadowRunner,
    ShadowState,
    ShadowTickReport,
)


def test_required_warmup_bars() -> None:
    assert required_warmup_bars("neg(cs_rank(ts_mean(funding_rate, 72)))") == 72
    assert required_warmup_bars("-cs_zscore(ts_mean(funding_rate, 6))") == 8
    assert required_warmup_bars("cs_rank(ts_delta(close, 24)) - cs_rank(ts_std(volume, 48))") == 48


def test_strategy_default_lookback_and_warmup_from_panel(tmp_path: Path) -> None:
    store = generate_synthetic_perp_dataset(tmp_path / "data", n_bars=300, n_symbols=6, seed=7)
    panel = store.load_stage("discovery")
    cfg = CrossSectionalPerpConfig(
        venue="BINANCE",
        symbols=tuple(panel.symbols),
        bar_step_minutes=240,
        factor_expression="neg(cs_rank(ts_mean(funding_rate, 72)))",
    )
    assert cfg.lookback_bars == 192
    strat = CrossSectionalPerpStrategy(cfg)
    assert strat._min_warmup_bars == 72

    warmed = strat.warmup_from_panel(panel)
    expected_warmed = min(panel.n_bars, cfg.lookback_bars)
    assert warmed == expected_warmed
    assert strat._sync_bar_count == expected_warmed
    assert len(strat._history_ts) == expected_warmed
    assert len(strat._history_close) == expected_warmed
    assert len(strat._history_funding) == expected_warmed
    assert strat._last_close_row is not None
    np.testing.assert_allclose(strat._last_close_row, panel.close[-1], equal_nan=True)


def test_public_book_client_parses_and_filters() -> None:
    payload = [
        {"symbol": "BTCUSDT", "bidPrice": "99995.0", "askPrice": "100005.0"},
        {"symbol": "ETHUSDT", "bidPrice": "3499.0", "askPrice": "3501.0"},
        {"symbol": "IGNOREDUSDT", "bidPrice": "1.0", "askPrice": "1.1"},
        {"symbol": "BADUSDT", "bidPrice": "0.0", "askPrice": "1.0"},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/fapi/v1/ticker/bookTicker"
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        book_client = BinancePublicBookClient(client=client)
        quotes = book_client.fetch_book_tickers(["BTCUSDT", "ETHUSDT", "BADUSDT"])

    assert quotes == {
        "BTCUSDT": (99995.0, 100005.0),
        "ETHUSDT": (3499.0, 3501.0),
    }


def _make_mock_book_client(symbols: list[str], half_spread_bps: float = 2.0) -> BinancePublicBookClient:
    frac = half_spread_bps / 10_000.0
    rows = [
        {
            "symbol": sym,
            "bidPrice": f"{100.0 * (1.0 - frac):.6f}",
            "askPrice": f"{100.0 * (1.0 + frac):.6f}",
        }
        for sym in symbols
    ]
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=rows))
    return BinancePublicBookClient(client=httpx.Client(transport=transport))


def test_mainnet_shadow_runner_lifecycle_and_idempotency(tmp_path: Path) -> None:
    store = generate_synthetic_perp_dataset(tmp_path / "data", n_bars=300, n_symbols=10, seed=42)
    panel = store.load_stage("discovery")
    const = load_constitution(Path("config/prereg_daily_rebal.yaml"))
    venue = load_venue("BINANCE")
    shadow_dir = tmp_path / "shadow"
    expected_pos_path = tmp_path / "expected_positions.json"

    book_client = _make_mock_book_client(panel.symbols, half_spread_bps=2.5)
    runner = MainnetShadowRunner(
        strategy_name="funding_carry_slow_72",
        factor_expression="neg(cs_rank(ts_mean(funding_rate, 72)))",
        symbols=panel.symbols,
        constitution=const,
        venue_cfg=venue,
        shadow_dir=shadow_dir,
        certified_sharpe=1.38,
        initial_capital=100_000.0,
        expected_positions_path=expected_pos_path,
        book_client=book_client,
    )

    # First step with 100 bars triggers initial rebalance and writes all outputs
    p1: PerpPanel = panel.slice_bars(0, 100)
    r1 = runner.step_once(panel_override=p1)
    assert r1.status == "stepped"
    assert r1.rebalanced is True
    assert r1.n_positions > 0
    assert r1.execution_cost_usd > 0.0
    assert abs(r1.avg_spread_bps - 5.0) < 0.05  # 2 * 2.5 bps half-spread
    assert r1.equity < 100_000.0
    assert r1.drift_action in ("KEEP", "ALERT", "RETIRE")

    assert (shadow_dir / "shadow_state.json").exists()
    assert (shadow_dir / "shadow_fills.jsonl").exists()
    assert (shadow_dir / "shadow_equity.jsonl").exists()
    assert expected_pos_path.exists()

    exp_payload = json.loads(expected_pos_path.read_text(encoding="utf-8"))
    assert exp_payload["mode"] == "mainnet_shadow"
    assert exp_payload["venue"] == "BINANCE"
    assert len(exp_payload["positions"]) == r1.n_positions

    fills = [json.loads(line) for line in (shadow_dir / "shadow_fills.jsonl").read_text().splitlines()]
    assert len(fills) == r1.n_positions
    assert all(abs(f["half_spread_bps"] - 2.5) < 0.05 for f in fills)

    # Repeating the exact same bar timestamp must be an idempotent no-op
    r_dup = runner.step_once(panel_override=p1)
    assert r_dup.status == "noop_same_bar"
    assert r_dup.rebalanced is False
    assert r_dup.execution_cost_usd == 0.0
    assert r_dup.equity == r1.equity

    # Advance one bar: settles MTM + funding, holds positions (rebalance_every_bars=6)
    p2 = panel.slice_bars(0, 101)
    r2 = runner.step_once(panel_override=p2)
    assert r2.status == "stepped"
    assert r2.rebalanced is False
    assert r2.execution_cost_usd == 0.0
    assert r2.bar_ts_ms is not None and r2.bar_ts_ms > r1.bar_ts_ms  # type: ignore[operator]

    # Insufficient warmup reports status cleanly without trading
    shadow_dir_short = tmp_path / "shadow_short"
    runner_short = MainnetShadowRunner(
        strategy_name="funding_carry_slow_72",
        factor_expression="neg(cs_rank(ts_mean(funding_rate, 72)))",
        symbols=panel.symbols,
        constitution=const,
        venue_cfg=venue,
        shadow_dir=shadow_dir_short,
        book_client=book_client,
    )
    r_short = runner_short.step_once(panel_override=panel.slice_bars(0, 20))
    assert r_short.status == "insufficient_warmup"
    assert r_short.rebalanced is False
    assert r_short.n_positions == 0

    book_client._client.close()  # type: ignore[union-attr]


def test_shadow_runner_skips_rest_before_next_bar_close(tmp_path: Path) -> None:
    const = load_constitution(Path("config/prereg_daily_rebal.yaml"))
    venue = load_venue("BINANCE")
    shadow_dir = tmp_path / "shadow_gated"
    shadow_dir.mkdir(parents=True, exist_ok=True)

    step_ms = 4 * 3600 * 1000
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    last_closed_open_ms = ((now_ms // step_ms) - 1) * step_ms
    seeded = ShadowState(
        strategy_name="funding_carry_slow_72",
        factor_expression="neg(cs_rank(ts_mean(funding_rate, 72)))",
        symbols=["BTCUSDT", "ETHUSDT"],
        initial_capital=100_000.0,
        equity=100_000.0,
        high_water_mark=100_000.0,
        last_bar_ts_ms=last_closed_open_ms,
        positions={"BTCUSDT": 0.5, "ETHUSDT": -10.0},
        last_leverage=1.0,
    )
    (shadow_dir / "shadow_state.json").write_text(seeded.model_dump_json(indent=2), encoding="utf-8")

    class FailingIngestor:
        def fetch_universe(self, *args, **kwargs):
            raise AssertionError("should not fetch klines before next bar close")

    class FailingBookClient:
        def fetch_book_tickers(self, *args, **kwargs):
            raise AssertionError("should not fetch book tickers before next bar close")

    runner = MainnetShadowRunner(
        strategy_name="funding_carry_slow_72",
        factor_expression="neg(cs_rank(ts_mean(funding_rate, 72)))",
        symbols=["BTCUSDT", "ETHUSDT"],
        constitution=const,
        venue_cfg=venue,
        shadow_dir=shadow_dir,
        ingestor=FailingIngestor(),  # type: ignore[arg-type]
        book_client=FailingBookClient(),  # type: ignore[arg-type]
    )
    report = runner.step_once()
    assert report.status == "noop_same_bar"
    assert report.bar_ts_ms == last_closed_open_ms
    assert report.n_positions == 2
    assert report.rebalanced is False


def test_shadow_runner_run_forever_survives_transient_error(tmp_path: Path, monkeypatch) -> None:
    const = load_constitution(Path("config/prereg_daily_rebal.yaml"))
    venue = load_venue("BINANCE")
    runner = MainnetShadowRunner(
        strategy_name="funding_carry_slow_72",
        factor_expression="neg(cs_rank(ts_mean(funding_rate, 72)))",
        symbols=["BTCUSDT", "ETHUSDT"],
        constitution=const,
        venue_cfg=venue,
        shadow_dir=tmp_path / "shadow_recover",
    )
    calls = {"count": 0}

    def fake_step_once() -> ShadowTickReport:
        calls["count"] += 1
        if calls["count"] == 1:
            raise httpx.ConnectError("transient")
        return ShadowTickReport(
            status="stepped",
            bar_ts_ms=1700000000000,
            bar_iso="2023-11-14T22:13:20+00:00",
            equity=100_000.0,
            bar_return=0.0,
            funding_pnl=0.0,
            execution_cost_usd=0.0,
            avg_spread_bps=1.5,
            turnover=0.0,
            gross_leverage=1.0,
            n_positions=2,
            rebalanced=False,
            drift_action="KEEP",
            drift_reason="ok",
        )

    monkeypatch.setattr(runner, "step_once", fake_step_once)
    runner.run_forever(poll_interval_sec=0, max_ticks=2)
    assert calls["count"] == 2


def test_fetch_top_volume_symbols_filters_and_ranks() -> None:
    server_ms = 1_800_000_000_000
    min_age_ms = 12 * 86_400_000
    old_onboard = server_ms - 30 * 86_400_000
    young_onboard = server_ms - 2 * 86_400_000

    exchange_info = {
        "serverTime": server_ms,
        "symbols": [
            {"symbol": "BTCUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT", "baseAsset": "BTC", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "ETHUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT", "baseAsset": "ETH", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "SOLUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT", "baseAsset": "SOL", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "AAVEUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT", "baseAsset": "AAVE", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "LOWVOLUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT", "baseAsset": "LOWVOL", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "YOUNGUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT", "baseAsset": "YOUNG", "status": "TRADING", "onboardDate": young_onboard},
            {"symbol": "USDCUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT", "baseAsset": "USDC", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "FDUSDUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT", "baseAsset": "FDUSD", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "BTCUSDT_261225", "contractType": "CURRENT_QUARTER", "quoteAsset": "USDT", "baseAsset": "BTC", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "BTCUSDC", "contractType": "PERPETUAL", "quoteAsset": "USDC", "baseAsset": "BTC", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "PAUSEDUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT", "baseAsset": "PAUSED", "status": "BREAK", "onboardDate": old_onboard},
            {"symbol": "\u00e9USDT", "contractType": "PERPETUAL", "quoteAsset": "USDT", "baseAsset": "NONASCII", "status": "TRADING", "onboardDate": old_onboard},
        ],
    }
    tickers = [
        {"symbol": "ETHUSDT", "quoteVolume": "900000000"},
        {"symbol": "BTCUSDT", "quoteVolume": "1500000000"},
        {"symbol": "SOLUSDT", "quoteVolume": "500000000"},
        {"symbol": "AAVEUSDT", "quoteVolume": "50000000"},
        {"symbol": "LOWVOLUSDT", "quoteVolume": "4999999"},
        {"symbol": "YOUNGUSDT", "quoteVolume": "2000000000"},
        {"symbol": "USDCUSDT", "quoteVolume": "5000000000"},
        {"symbol": "FDUSDUSDT", "quoteVolume": "3000000000"},
        {"symbol": "BTCUSDT_261225", "quoteVolume": "4000000000"},
        {"symbol": "BTCUSDC", "quoteVolume": "4000000000"},
        {"symbol": "PAUSEDUSDT", "quoteVolume": "4000000000"},
        {"symbol": "\u00e9USDT", "quoteVolume": "4000000000"},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/fapi/v1/exchangeInfo":
            return httpx.Response(200, json=exchange_info)
        if request.url.path == "/fapi/v1/ticker/24hr":
            return httpx.Response(200, json=tickers)
        raise AssertionError(f"Unexpected path: {request.url.path}")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ing = BinanceFuturesIngestor(client=client)
        top3 = ing.fetch_top_volume_symbols(
            top_n=3,
            min_24h_quote_volume_usd=5_000_000.0,
            min_age_ms=min_age_ms,
            volume_window_days=1,
        )
    assert top3 == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]


def test_shadow_runner_dynamic_top_n_rotation_closes_dropped_position(tmp_path: Path) -> None:
    store = generate_synthetic_perp_dataset(tmp_path / "data", n_bars=300, n_symbols=11, seed=99)
    full_df = pl.read_parquet(tmp_path / "data" / "discovery.parquet")
    all_symbols = sorted(full_df.get_column("symbol").unique().to_list())
    dropped_sym = all_symbols[0]
    active_top = all_symbols[1:]  # 10 active symbols; dropped_sym rotated out

    unique_ts = full_df.get_column("ts").unique().sort().to_list()
    prev_ts = int(unique_ts[-2])

    const = load_constitution(Path("config/prereg_daily_rebal.yaml"))
    venue = load_venue("BINANCE")
    shadow_dir = tmp_path / "shadow_rotate"
    shadow_dir.mkdir(parents=True, exist_ok=True)
    expected_pos_path = tmp_path / "expected_positions.json"

    seeded = ShadowState(
        strategy_name="funding_carry_slow_72",
        factor_expression="neg(cs_rank(ts_mean(funding_rate, 72)))",
        symbols=all_symbols,
        universe_mode="top_10",
        initial_capital=100_000.0,
        equity=100_000.0,
        high_water_mark=100_000.0,
        positions={dropped_sym: 100.0},
        last_close_prices={dropped_sym: 100.0},
        last_bar_ts_ms=prev_ts,
        bar_count=6,  # divisible by rebalance_every_bars=6
    )
    (shadow_dir / "shadow_state.json").write_text(seeded.model_dump_json(indent=2), encoding="utf-8")

    requested: dict[str, list[str]] = {}

    class FakeIngestor:
        def fetch_top_volume_symbols(self, **kwargs):
            return list(active_top)

        def fetch_universe(self, symbols: list[str], interval: str = "4h", limit: int = 500) -> pl.DataFrame:
            requested["symbols"] = list(symbols)
            return full_df.filter(pl.col("symbol").is_in(symbols))

    book_client = _make_mock_book_client(all_symbols, half_spread_bps=2.0)
    runner = MainnetShadowRunner(
        strategy_name="funding_carry_slow_72",
        factor_expression="neg(cs_rank(ts_mean(funding_rate, 72)))",
        top_n=10,
        constitution=const,
        venue_cfg=venue,
        shadow_dir=shadow_dir,
        expected_positions_path=expected_pos_path,
        ingestor=FakeIngestor(),  # type: ignore[arg-type]
        book_client=book_client,
    )
    report = runner.step_once()
    assert report.status == "stepped"
    assert report.rebalanced is True
    assert dropped_sym in requested["symbols"]

    new_state = ShadowState.model_validate_json((shadow_dir / "shadow_state.json").read_text(encoding="utf-8"))
    assert dropped_sym not in new_state.positions
    assert new_state.universe_mode == "top_10"
    assert new_state.symbols == active_top

    fills = [json.loads(line) for line in (shadow_dir / "shadow_fills.jsonl").read_text().splitlines()]
    closing_fills = [f for f in fills if f["symbol"] == dropped_sym]
    assert len(closing_fills) == 1
    assert closing_fills[0]["side"] == "SELL"
    assert abs(closing_fills[0]["delta_qty"] + 100.0) < 1e-9

    exp_payload = json.loads(expected_pos_path.read_text(encoding="utf-8"))
    assert exp_payload["universe_mode"] == "top_10"
    assert dropped_sym not in exp_payload["positions"]

    book_client._client.close()  # type: ignore[union-attr]


def test_shadow_runner_replays_missed_bars_chronologically(tmp_path: Path) -> None:
    store = generate_synthetic_perp_dataset(tmp_path / "data", n_bars=300, n_symbols=10, seed=77)
    panel = store.load_stage("discovery")
    const = load_constitution(Path("config/prereg_daily_rebal.yaml"))
    venue = load_venue("BINANCE")
    shadow_dir = tmp_path / "shadow_replay"

    book_client = _make_mock_book_client(panel.symbols, half_spread_bps=2.0)
    runner = MainnetShadowRunner(
        strategy_name="funding_carry_slow_72",
        factor_expression="neg(cs_rank(ts_mean(funding_rate, 72)))",
        symbols=panel.symbols,
        constitution=const,
        venue_cfg=venue,
        shadow_dir=shadow_dir,
        book_client=book_client,
    )

    # Initial tick enters on bar index 99 (bar_count=0 -> rebalances)
    r1 = runner.step_once(panel_override=panel.slice_bars(0, 100))
    assert r1.status == "stepped"
    assert r1.rebalanced is True
    assert r1.replayed_bars == 1
    state_after_1 = ShadowState.model_validate_json((shadow_dir / "shadow_state.json").read_text(encoding="utf-8"))
    assert state_after_1.bar_count == 1

    # Simulate waking up 7 bars later across the daily rebalance boundary (bar_count=6)
    r_catchup = runner.step_once(panel_override=panel.slice_bars(0, 107))
    assert r_catchup.status == "stepped"
    assert r_catchup.replayed_bars == 7

    final_state = ShadowState.model_validate_json((shadow_dir / "shadow_state.json").read_text(encoding="utf-8"))
    assert final_state.bar_count == 8
    assert final_state.last_bar_ts_ms == int(panel.timestamps[106])

    equity_rows = [json.loads(line) for line in (shadow_dir / "shadow_equity.jsonl").read_text().splitlines()]
    assert len(equity_rows) == 8
    assert [row["bar_ts_ms"] for row in equity_rows] == [int(t) for t in panel.timestamps[99:107]]
    rebal_flags = [row["rebalanced"] for row in equity_rows]
    assert rebal_flags == [True, False, False, False, False, False, True, False]

    book_client._client.close()  # type: ignore[union-attr]


def test_fetch_top_volume_symbols_14d_median_and_hysteresis() -> None:
    day_ms = 86_400_000
    server_ms = 1_800_000_000_000 + 12 * 3_600_000
    old_onboard = server_ms - 60 * day_ms

    # Closed daily bar open timestamps (14 days ending before server_ms)
    last_closed_open = ((server_ms // day_ms) - 1) * day_ms
    closed_opens = [last_closed_open - (13 - i) * day_ms for i in range(14)]

    def make_klines(vols: list[float]) -> list[list]:
        return [
            [ts, "1", "1", "1", "1", "1", ts + day_ms - 1, f"{v:.1f}"]
            for ts, v in zip(closed_opens, vols, strict=True)
        ]

    # PUMPCOINUSDT has a huge 1-day spike ($900M) but $2M median over 14d
    daily_vols = {
        "BTCUSDT": [10_000_000_000.0] * 14,
        "ETHUSDT": [5_000_000_000.0] * 14,
        "SOLUSDT": [1_000_000_000.0] * 14,
        "XRPUSDT": [400_000_000.0] * 14,
        "ADAUSDT": [200_000_000.0] * 14,
        "DOGEUSDT": [100_000_000.0] * 14,
        "PUMPCOINUSDT": [2_000_000.0] * 13 + [900_000_000.0],
    }

    exchange_info = {
        "serverTime": server_ms,
        "symbols": [
            {
                "symbol": sym,
                "contractType": "PERPETUAL",
                "quoteAsset": "USDT",
                "baseAsset": sym.replace("USDT", ""),
                "status": "TRADING",
                "onboardDate": old_onboard,
            }
            for sym in daily_vols
        ],
    }
    tickers = [
        {"symbol": sym, "quoteVolume": f"{vols[-1]:.1f}"}
        for sym, vols in daily_vols.items()
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/fapi/v1/exchangeInfo":
            return httpx.Response(200, json=exchange_info)
        if request.url.path == "/fapi/v1/ticker/24hr":
            return httpx.Response(200, json=tickers)
        if request.url.path == "/fapi/v1/klines":
            sym = request.url.params["symbol"]
            return httpx.Response(200, json=make_klines(daily_vols[sym]))
        raise AssertionError(f"Unexpected path: {request.url.path}")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ing = BinanceFuturesIngestor(client=client)
        # Without incumbents: PUMPCOINUSDT spike rejected; strict top 3 selected
        no_inc = ing.fetch_top_volume_symbols(
            top_n=3,
            min_24h_quote_volume_usd=5_000_000.0,
            volume_window_days=14,
            hysteresis_buffer=2,
        )
        assert no_inc == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

        # With incumbents [BTC (1), ADA (5), DOGE (6)], keep_limit=5:
        # BTC & ADA stay; DOGE (rank 6) exits; ETH (rank 2) enters
        with_inc = ing.fetch_top_volume_symbols(
            top_n=3,
            min_24h_quote_volume_usd=5_000_000.0,
            volume_window_days=14,
            incumbents=["BTCUSDT", "ADAUSDT", "DOGEUSDT"],
            hysteresis_buffer=2,
        )
        assert with_inc == ["BTCUSDT", "ETHUSDT", "ADAUSDT"]


def test_fetch_multi_asset_universe_splits_tradfi_and_crypto() -> None:
    server_ms = 1_800_000_000_000
    old_onboard = server_ms - 60 * 86_400_000
    exchange_info = {
        "serverTime": server_ms,
        "symbols": [
            {"symbol": "SPCXUSDT", "contractType": "TRADIFI_PERPETUAL", "quoteAsset": "USDT", "baseAsset": "SPCX", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "NVDAUSDT", "contractType": "TRADIFI_PERPETUAL", "quoteAsset": "USDT", "baseAsset": "NVDA", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "XAUUSDT", "contractType": "TRADIFI_PERPETUAL", "quoteAsset": "USDT", "baseAsset": "XAU", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "BTCUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT", "baseAsset": "BTC", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "ETHUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT", "baseAsset": "ETH", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "SOLUSDT", "contractType": "PERPETUAL", "quoteAsset": "USDT", "baseAsset": "SOL", "status": "TRADING", "onboardDate": old_onboard},
        ],
    }
    tickers = [
        {"symbol": "SPCXUSDT", "quoteVolume": "25000000"},
        {"symbol": "NVDAUSDT", "quoteVolume": "80000000"},
        {"symbol": "XAUUSDT", "quoteVolume": "50000000"},
        {"symbol": "BTCUSDT", "quoteVolume": "900000000"},
        {"symbol": "ETHUSDT", "quoteVolume": "600000000"},
        {"symbol": "SOLUSDT", "quoteVolume": "100000000"},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/fapi/v1/exchangeInfo":
            return httpx.Response(200, json=exchange_info)
        if request.url.path == "/fapi/v1/ticker/24hr":
            return httpx.Response(200, json=tickers)
        raise AssertionError(f"Unexpected path: {request.url.path}")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ing = BinanceFuturesIngestor(client=client)
        syms, cls_map = ing.fetch_multi_asset_universe(
            tradfi_n=2,
            crypto_n=2,
            min_24h_quote_volume_usd=2_000_000.0,
            volume_window_days=1,
        )

    assert syms == ["NVDAUSDT", "XAUUSDT", "BTCUSDT", "ETHUSDT"]
    assert cls_map == {
        "NVDAUSDT": "tradfi",
        "XAUUSDT": "tradfi",
        "BTCUSDT": "crypto",
        "ETHUSDT": "crypto",
    }


def test_sleeve_neutral_weights_enforces_70_30_tradfi_crypto_split() -> None:
    from perp_quant.backtest.engine import compute_sleeve_neutral_weights

    symbols = [
        "SPCXUSDT", "NVDAUSDT", "TSLAUSDT", "QQQUSDT", "XAUUSDT", "XAGUSDT",
        "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT",
    ]
    asset_classes = {
        **{s: "tradfi" for s in symbols[:6]},
        **{s: "crypto" for s in symbols[6:]},
    }
    # Artificially make ALL crypto scores higher than ALL tradfi scores.
    # Sleeve-neutral allocation must still enforce exact 70% TradFi / 30% Crypto dollar-neutral legs.
    scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 100.0, 101.0, 102.0, 103.0], dtype=np.float64)
    valid = np.ones(len(symbols), dtype=bool)
    w = compute_sleeve_neutral_weights(
        scores_row=scores,
        valid_row=valid,
        symbols=symbols,
        asset_classes=asset_classes,
        sleeve_weights={"tradfi": 0.70, "crypto": 0.30},
        quantile=0.33,
        max_single_weight=0.25,
        min_active_symbols=4,
    )

    tradfi_w = w[:6]
    crypto_w = w[6:]
    assert abs(float(np.sum(np.abs(tradfi_w))) - 0.70) < 1e-9
    assert abs(float(np.sum(np.abs(crypto_w))) - 0.30) < 1e-9
    assert abs(float(np.sum(tradfi_w))) < 1e-9
    assert abs(float(np.sum(crypto_w))) < 1e-9
    assert abs(float(np.sum(np.abs(w))) - 1.0) < 1e-9


def test_tradfi_universe_excludes_leveraged_etfs_and_duplicates() -> None:
    server_ms = 1_800_000_000_000
    old_onboard = server_ms - 60 * 86_400_000
    exchange_info = {
        "serverTime": server_ms,
        "symbols": [
            {"symbol": "SOXLUSDT", "contractType": "TRADIFI_PERPETUAL", "quoteAsset": "USDT", "baseAsset": "SOXL", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "SOXSUSDT", "contractType": "TRADIFI_PERPETUAL", "quoteAsset": "USDT", "baseAsset": "SOXS", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "TQQQUSDT", "contractType": "TRADIFI_PERPETUAL", "quoteAsset": "USDT", "baseAsset": "TQQQ", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "KORUUSDT", "contractType": "TRADIFI_PERPETUAL", "quoteAsset": "USDT", "baseAsset": "KORU", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "SKHYUSDT", "contractType": "TRADIFI_PERPETUAL", "quoteAsset": "USDT", "baseAsset": "SKHY", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "NVDAUSDT", "contractType": "TRADIFI_PERPETUAL", "quoteAsset": "USDT", "baseAsset": "NVDA", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "XAUUSDT", "contractType": "TRADIFI_PERPETUAL", "quoteAsset": "USDT", "baseAsset": "XAU", "status": "TRADING", "onboardDate": old_onboard},
            {"symbol": "SPCXUSDT", "contractType": "TRADIFI_PERPETUAL", "quoteAsset": "USDT", "baseAsset": "SPCX", "status": "TRADING", "onboardDate": old_onboard},
        ],
    }
    tickers = [
        {"symbol": "SOXLUSDT", "quoteVolume": "900000000"},
        {"symbol": "SOXSUSDT", "quoteVolume": "800000000"},
        {"symbol": "TQQQUSDT", "quoteVolume": "700000000"},
        {"symbol": "KORUUSDT", "quoteVolume": "600000000"},
        {"symbol": "SKHYUSDT", "quoteVolume": "500000000"},
        {"symbol": "NVDAUSDT", "quoteVolume": "80000000"},
        {"symbol": "XAUUSDT", "quoteVolume": "60000000"},
        {"symbol": "SPCXUSDT", "quoteVolume": "40000000"},
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/fapi/v1/exchangeInfo":
            return httpx.Response(200, json=exchange_info)
        if request.url.path == "/fapi/v1/ticker/24hr":
            return httpx.Response(200, json=tickers)
        raise AssertionError(f"Unexpected path: {request.url.path}")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ing = BinanceFuturesIngestor(client=client)
        syms = ing.fetch_top_volume_symbols(
            top_n=3,
            min_24h_quote_volume_usd=2_000_000.0,
            volume_window_days=1,
            asset_class="tradfi",
        )
    assert syms == ["NVDAUSDT", "XAUUSDT", "SPCXUSDT"]


def test_eval_multi_sleeve_scores_evaluates_independent_sleeve_factors(tmp_path: Path) -> None:
    from perp_quant.backtest.engine import eval_multi_sleeve_scores

    store = generate_synthetic_perp_dataset(tmp_path / "data", n_bars=60, n_symbols=6, seed=11)
    panel = store.load_stage("discovery")
    # Force monotonically increasing closes across columns [0..5] on the last bar
    panel.close[-1] = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=np.float64)
    pit_mask = np.ones(panel.shape, dtype=bool)
    asset_classes = {
        panel.symbols[0]: "tradfi",
        panel.symbols[1]: "tradfi",
        panel.symbols[2]: "tradfi",
        panel.symbols[3]: "crypto",
        panel.symbols[4]: "crypto",
        panel.symbols[5]: "crypto",
    }
    scores = eval_multi_sleeve_scores(
        panel=panel,
        pit_mask=pit_mask,
        default_expr="cs_rank(close)",
        asset_classes=asset_classes,
        sleeve_factors={
            "tradfi": "neg(cs_rank(close))",  # lower close gets higher score inside tradfi
            "crypto": "cs_rank(close)",       # higher close gets higher score inside crypto
        },
    )
    last = scores[-1]
    assert last[0] > last[1] > last[2]  # tradfi reversed ranking
    assert last[5] > last[4] > last[3]  # crypto ascending ranking
    # Each sleeve is ranked strictly within its own 3 symbols (same absolute score magnitude set)
    np.testing.assert_allclose(np.sort(np.abs(last[:3])), np.sort(np.abs(last[3:])))






