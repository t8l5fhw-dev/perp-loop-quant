"""Tests for standalone KillSwitchDaemon and live DriftMonitor."""

from __future__ import annotations

import numpy as np

from perp_quant.config import load_constitution
from perp_quant.watchdog.drift_monitor import DriftMonitor
from perp_quant.watchdog.kill_switch import (
    AccountSnapshot,
    KillSwitchDaemon,
    MockWatchdogVenueClient,
    PositionSnapshot,
)


def _open_positions() -> list[PositionSnapshot]:
    return [
        PositionSnapshot(symbol="BTCUSDT", qty=0.5, notional_usd=25_000.0),
        PositionSnapshot(symbol="ETHUSDT", qty=-10.0, notional_usd=25_000.0),
    ]


def test_kill_switch_healthy_does_not_flatten() -> None:
    cfg = load_constitution().watchdog
    client = MockWatchdogVenueClient(positions=_open_positions())
    daemon = KillSwitchDaemon(client, cfg)
    actions = daemon.evaluate_once(expected_positions={"BTCUSDT": 0.5, "ETHUSDT": -10.0})
    assert len(actions) == 1
    assert actions[0].severity == "info"
    assert client.canceled_all is False
    assert client.closed_positions == []


def test_kill_switch_triggers_on_drawdown() -> None:
    cfg = load_constitution().watchdog
    client = MockWatchdogVenueClient(
        account=AccountSnapshot(equity=90_000.0, day_start_equity=100_000.0, peak_equity=100_000.0, margin_ratio=0.70),
        positions=_open_positions(),
    )
    daemon = KillSwitchDaemon(client, cfg)
    actions = daemon.evaluate_once()
    assert actions[0].severity == "critical"
    assert "daily_drawdown" in actions[0].detail
    assert client.canceled_all is True
    assert len(client.closed_positions) == 2


def test_kill_switch_triggers_on_low_margin_ratio() -> None:
    cfg = load_constitution().watchdog
    client = MockWatchdogVenueClient(
        account=AccountSnapshot(equity=100_000.0, day_start_equity=100_000.0, peak_equity=100_000.0, margin_ratio=0.05),
        positions=_open_positions(),
    )
    daemon = KillSwitchDaemon(client, cfg)
    actions = daemon.evaluate_once()
    assert actions[0].severity == "critical"
    assert "low_margin_ratio" in actions[0].detail
    assert client.canceled_all is True
    assert len(client.closed_positions) == 2


def test_kill_switch_triggers_on_position_drift() -> None:
    cfg = load_constitution().watchdog
    client = MockWatchdogVenueClient(positions=_open_positions())
    daemon = KillSwitchDaemon(client, cfg)
    actions = daemon.evaluate_once(expected_positions={"BTCUSDT": 0.2, "ETHUSDT": -10.0})
    assert actions[0].severity == "critical"
    assert "position_drift" in actions[0].detail
    assert client.canceled_all is True
    assert len(client.closed_positions) == 2


def test_kill_switch_triggers_on_extreme_funding_spike() -> None:
    cfg = load_constitution().watchdog
    client = MockWatchdogVenueClient(
        positions=_open_positions(),
        funding_rates={"BTCUSDT": 0.012},  # 1.2% per 8h spike
    )
    daemon = KillSwitchDaemon(client, cfg)
    actions = daemon.evaluate_once()
    assert actions[0].severity == "critical"
    assert "extreme_funding_spike" in actions[0].detail
    assert client.canceled_all is True
    assert len(client.closed_positions) == 2


def test_drift_monitor_retires_and_emits_ticket(tmp_path) -> None:
    tickets_dir = tmp_path / "tickets"
    mon = DriftMonitor(min_bars=30, tickets_dir=tickets_dir)
    rng = np.random.default_rng(9)
    decayed_returns = rng.normal(-0.002, 0.005, size=60)
    report = mon.evaluate(
        live_returns=decayed_returns,
        realized_slippage_bps=3.0,
        modeled_slippage_bps=3.0,
        strategy_name="funding_carry_6",
        expression="-cs_zscore(ts_mean(funding_rate, 6))",
        certified_sharpe=2.0,
    )
    assert report.action == "RETIRE"
    assert report.ticket is not None
    assert (tickets_dir / f"{report.ticket.ticket_id}.json").exists()


def test_kill_switch_reads_expected_positions_file(tmp_path) -> None:
    import json

    exp_file = tmp_path / "expected_positions.json"
    exp_file.write_text(
        json.dumps({"venue": "BINANCE", "positions": {"BTCUSDT": 0.1, "ETHUSDT": -10.0}}),
        encoding="utf-8",
    )
    cfg = load_constitution().watchdog
    client = MockWatchdogVenueClient(positions=_open_positions())
    daemon = KillSwitchDaemon(client, cfg, expected_positions_path=exp_file)
    actions = daemon.evaluate_once()
    assert actions[0].severity == "critical"
    assert "position_drift" in actions[0].detail
    assert client.canceled_all is True
    assert len(client.closed_positions) == 2
