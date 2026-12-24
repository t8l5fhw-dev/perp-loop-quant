"""Integration tests for NautilusTrader BacktestEngine, vol targeting, post_only_ioc, and live TradingNodeConfig."""

from __future__ import annotations

import json

from nautilus_trader.live.config import TradingNodeConfig

from perp_quant.config import load_constitution, load_venue
from perp_quant.data.synthetic import generate_synthetic_perp_dataset
from perp_quant.nautilus.live_config import build_binance_trading_node_config
from perp_quant.nautilus.live_node import validate_live_setup
from perp_quant.nautilus.precision_backtest import run_nautilus_precision_backtest
from perp_quant.nautilus.strategy import CrossSectionalPerpConfig


def test_nautilus_backtest_market_and_expected_positions_export(tmp_path) -> None:
    store = generate_synthetic_perp_dataset(tmp_path / "data", venue="BINANCE", n_symbols=8, n_bars=600, seed=42)
    val_panel = store.load_stage("validation")
    const = load_constitution()
    venue = load_venue("BINANCE")
    exp_path = tmp_path / "runtime_state" / "expected_positions.json"

    report = run_nautilus_precision_backtest(
        panel=val_panel,
        factor_expression="-cs_zscore(ts_mean(funding_rate, 6))",
        venue_cfg=venue,
        constitution=const,
        initial_capital=100_000.0,
        max_symbols=6,
        max_bars=80,
        execution_mode="market",
        expected_positions_path=str(exp_path),
    )

    assert report.status == "ok"
    assert report.execution_mode == "market"
    assert report.nautilus_order_count > 0
    assert report.nautilus_fill_count > 0
    assert report.funding_updates_received > 0
    assert report.rebalance_count > 0
    assert report.final_leverage > 0.0
    assert report.final_leverage <= const.portfolio.max_gross_leverage + 1e-9

    assert exp_path.exists()
    data = json.loads(exp_path.read_text(encoding="utf-8"))
    assert data["venue"] == "BINANCE"
    assert len(data["positions"]) >= 2


def test_nautilus_backtest_post_only_ioc_mode(tmp_path) -> None:
    store = generate_synthetic_perp_dataset(tmp_path / "data", venue="BINANCE", n_symbols=8, n_bars=600, seed=42)
    val_panel = store.load_stage("validation")
    const = load_constitution()
    venue = load_venue("BINANCE")

    report = run_nautilus_precision_backtest(
        panel=val_panel,
        factor_expression="-cs_zscore(ts_mean(funding_rate, 6))",
        venue_cfg=venue,
        constitution=const,
        initial_capital=100_000.0,
        max_symbols=6,
        max_bars=60,
        execution_mode="post_only_ioc",
    )
    assert report.execution_mode == "post_only_ioc"
    assert report.nautilus_order_count > 0
    assert report.rebalance_count > 0


def test_binance_trading_node_config_builds_valid_instance() -> None:
    strat_cfg = CrossSectionalPerpConfig(
        venue="BINANCE",
        symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"),
        factor_expression="-cs_zscore(ts_mean(funding_rate, 6))",
        execution_mode="post_only_ioc",
    )
    node_cfg = build_binance_trading_node_config(strat_cfg, testnet=True)
    assert isinstance(node_cfg, TradingNodeConfig)
    assert "BINANCE" in node_cfg.data_clients
    assert "BINANCE" in node_cfg.exec_clients
    assert node_cfg.exec_engine.reconciliation is True

    summary = validate_live_setup(strat_cfg, testnet=True)
    assert summary["config_valid"] is True
    assert summary["environment"] == "testnet"
