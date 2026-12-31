"""Offline unit tests for extreme funding guard, time-series CTA mode, and 500u shadow sizing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from perp_quant.backtest.engine import (
    build_pit_tradable_mask,
    compute_sleeve_neutral_weights,
    compute_time_series_weights,
    run_cross_sectional_backtest,
)
from perp_quant.config import load_constitution, load_venue
from perp_quant.data.schema import PerpPanel
from perp_quant.shadow.runner import MainnetShadowRunner


def _make_panel(
    symbols: list[str],
    n_bars: int = 30,
    drift: np.ndarray | None = None,
    funding: np.ndarray | None = None,
    bar_hours: int = 4,
) -> PerpPanel:
    T, N = n_bars, len(symbols)
    step_ms = bar_hours * 3600 * 1000
    ts = np.arange(T, dtype=np.int64) * step_ms + 1_700_000_000_000
    if drift is None:
        drift = np.full(N, 0.005, dtype=np.float64)
    close = np.zeros((T, N), dtype=np.float64)
    close[0] = 100.0
    for t in range(1, T):
        close[t] = close[t - 1] * (1.0 + drift)
    fr = funding.copy() if funding is not None else np.zeros((T, N), dtype=np.float64)
    return PerpPanel(
        timestamps=ts,
        symbols=list(symbols),
        open=close.copy(),
        high=close * 1.005,
        low=close * 0.995,
        close=close,
        mark_price=close.copy(),
        mark_low=close * 0.995,
        mark_high=close * 1.005,
        volume=np.full((T, N), 1_000_000.0),
        quote_volume=np.full((T, N), 10_000_000.0),
        funding_rate=fr,
        open_interest=np.full((T, N), 1_000_000.0),
        basis=np.zeros((T, N)),
        is_listed=np.ones((T, N), dtype=bool),
    )


def test_causal_funding_guard_masks_spike_window() -> None:
    syms = ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT"]
    fr = np.zeros((20, 4), dtype=np.float64)
    fr[10, 1] = -0.028  # SAMSUNG-like extreme funding spike at bar 10
    panel = _make_panel(syms, n_bars=20, funding=fr)

    base_const = load_constitution("config/prereg_multi_asset.yaml")
    const = base_const.model_copy(
        update={
            "portfolio": base_const.portfolio.model_copy(
                update={"max_abs_funding_rate": 0.0025, "funding_guard_lookback_bars": 4}
            )
        }
    )
    pit = build_pit_tradable_mask(panel, const)

    # Strictly causal: bars before spike (0..9) must remain tradable
    assert bool(np.all(pit[:10, 1]))
    # Bars 10..13 (lookback=4) must be blocked
    assert not bool(np.any(pit[10:14, 1]))
    # Bar 14 onwards must recover
    assert bool(np.all(pit[14:, 1]))
    # Unaffected symbols stay tradable throughout
    assert bool(np.all(pit[:, 0]))


def test_time_series_cta_allows_directional_exposure() -> None:
    syms = ["XAUUSDT", "CLUSDT", "SPYUSDT", "QQQUSDT"]
    # All 4 assets trend steadily upward
    panel = _make_panel(syms, n_bars=40, drift=np.array([0.006, 0.008, 0.005, 0.007]))
    base_const = load_constitution("config/prereg_multi_asset.yaml")
    const = base_const.model_copy(
        update={
            "portfolio": base_const.portfolio.model_copy(
                update={
                    "portfolio_mode": "time_series",
                    "sleeve_weights": {},
                    "sleeve_modes": {},
                    "rebalance_every_bars": 1,
                    "max_single_weight": 0.40,
                    "max_gross_leverage": 1.5,
                }
            )
        }
    )
    venue = load_venue("BINANCE")
    scores = np.ones((40, 4), dtype=np.float64)
    w = compute_time_series_weights(scores[0], np.ones(4, dtype=bool), max_single_weight=0.40, min_active_symbols=2)
    assert float(np.sum(w)) == pytest.approx(1.0)

    res = run_cross_sectional_backtest(scores, panel, venue, const)
    assert float(np.mean(np.sum(res.weights[5:], axis=1))) > 0.5
    assert float(np.sum(res.net_returns)) > 0.0


def test_mixed_sleeve_modes_cta_and_cross_sectional() -> None:
    syms = ["NVDAUSDT", "QQQUSDT", "XAUUSDT", "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT"]
    ac = {
        "NVDAUSDT": "tradfi",
        "QQQUSDT": "tradfi",
        "XAUUSDT": "tradfi",
        "BTCUSDT": "crypto",
        "ETHUSDT": "crypto",
        "SOLUSDT": "crypto",
        "DOGEUSDT": "crypto",
    }
    # All tradfi positive signal (+1); crypto ranked across 4 names
    scores = np.array([1.0, 1.0, 1.0, 1.0, 0.5, -0.5, -1.0], dtype=np.float64)
    valid = np.ones(len(syms), dtype=bool)
    w = compute_sleeve_neutral_weights(
        scores_row=scores,
        valid_row=valid,
        symbols=syms,
        asset_classes=ac,
        sleeve_weights={"tradfi": 0.70, "crypto": 0.30},
        quantile=0.25,
        max_single_weight=0.40,
        min_active_symbols=4,
        portfolio_mode="cross_sectional",
        sleeve_modes={"tradfi": "time_series", "crypto": "cross_sectional"},
    )
    tradfi_net = float(np.sum(w[:3]))
    crypto_net = float(np.sum(w[3:]))
    assert tradfi_net > 0.65  # All tradfi names long directionally
    assert abs(crypto_net) < 1e-9  # Crypto sleeve remains strictly dollar-neutral


class _MockBookClient:
    def __init__(self, fr_map: dict[str, tuple[float, float, float]] | None = None):
        self.fr_map = fr_map or {}

    def fetch_book_tickers(self, symbols: list[str] | None = None) -> dict[str, tuple[float, float]]:
        return {s: (99.99, 100.01) for s in (symbols or [])}

    def fetch_premium_index(
        self, symbols: list[str] | None = None
    ) -> dict[str, tuple[float, float, float]]:
        return dict(self.fr_map)


def test_shadow_500u_and_emergency_funding_flatten(tmp_path: Path) -> None:
    syms = ["AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT", "FFFUSDT"]
    drift = np.array([0.02, 0.015, 0.005, -0.005, -0.015, -0.02])
    panel = _make_panel(syms, n_bars=40, drift=drift)
    base_const = load_constitution("config/prereg_multi_asset.yaml")
    const = base_const.model_copy(
        update={
            "portfolio": base_const.portfolio.model_copy(
                update={
                    "rebalance_every_bars": 6,
                    "long_short_quantile": 0.30,
                    "max_single_weight": 0.30,
                    "sleeve_weights": {},
                    "sleeve_factors": {},
                    "max_abs_funding_rate": 0.0025,
                    "funding_guard_lookback_bars": 6,
                }
            )
        }
    )
    venue = load_venue("BINANCE")
    book = _MockBookClient()
    runner = MainnetShadowRunner(
        strategy_name="test_500u",
        factor_expression="cs_rank(ts_ret(close, 10))",
        symbols=syms,
        constitution=const,
        venue_cfg=venue,
        shadow_dir=tmp_path / "shadow",
        initial_capital=500.0,
        min_order_notional_usd=5.0,
        lookback_bars=30,
        book_client=book,  # type: ignore[arg-type]
    )

    # Bar 0 triggers initial rebalance
    r1 = runner.step_once(panel_override=panel.slice_bars(0, 35))
    assert r1.status == "stepped"
    assert r1.rebalanced is True
    assert r1.n_positions >= 2
    state_after = json.loads((tmp_path / "shadow" / "shadow_state.json").read_text())
    held_sym = next(iter(state_after["positions"].keys()))
    assert abs(state_after["positions"][held_sym] * state_after["last_close_prices"][held_sym]) >= 5.0

    # Bar 1 is a non-rebalance bar; inject extreme funding spike on held_sym
    book.fr_map = {held_sym: (-0.028, 100.0, 100.0)}
    r2 = runner.step_once(panel_override=panel.slice_bars(0, 36))
    assert r2.status == "stepped"
    assert r2.rebalanced is False
    state_after_guard = json.loads((tmp_path / "shadow" / "shadow_state.json").read_text())
    assert held_sym not in state_after_guard["positions"]

    fills = [
        json.loads(line)
        for line in (tmp_path / "shadow" / "shadow_fills.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert any(f["symbol"] == held_sym and f.get("reason") == "funding_guard" for f in fills)
