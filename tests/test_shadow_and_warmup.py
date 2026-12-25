"""Offline tests for DSL warmup sizing, strategy REST warmup, and Mainnet Shadow Mode."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np

from perp_quant.config import load_constitution, load_venue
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

