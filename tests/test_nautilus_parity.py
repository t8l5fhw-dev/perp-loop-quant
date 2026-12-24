"""Integration test executing real NautilusTrader BacktestEngine with CrossSectionalPerpStrategy."""

from __future__ import annotations

from perp_quant.config import load_constitution, load_venue
from perp_quant.data.synthetic import generate_synthetic_perp_dataset
from perp_quant.nautilus.live_config import build_binance_live_config, build_hyperliquid_live_config
from perp_quant.nautilus.precision_backtest import run_nautilus_precision_backtest
from perp_quant.nautilus.strategy import CrossSectionalPerpConfig, round_sig_figs


def test_nautilus_backtest_engine_executes_and_receives_funding(tmp_path) -> None:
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
        max_bars=80,
    )

    assert report.status == "ok"
    assert report.nautilus_order_count > 0
    assert report.nautilus_fill_count > 0
    assert report.funding_updates_received > 0
    assert report.rebalance_count > 0


def test_hyperliquid_sig_figs_and_live_configs() -> None:
    assert round_sig_figs(12345.67, 5) == 12346.0
    assert round_sig_figs(0.0123456, 5) == 0.012346

    cfg = CrossSectionalPerpConfig(venue="BINANCE", symbols=("BTCUSDT", "ETHUSDT"))
    bn_cfg = build_binance_live_config(cfg, testnet=True)
    hl_cfg = build_hyperliquid_live_config(cfg, testnet=True)
    assert bn_cfg["environment"] == "testnet"
    assert bn_cfg["reconciliation"] is True
    assert hl_cfg["environment"] == "testnet"
    assert hl_cfg["exec_client"]["normalize_prices"] is True
