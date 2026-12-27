"""Tests for perpetual backtest engine: funding settlement, 2x costs, mark-price liquidation, PIT mask."""

from __future__ import annotations

import numpy as np

from perp_quant.backtest.engine import (
    _normalize_dollar_neutral_weights,
    compute_causal_asset_vols,
    run_cross_sectional_backtest,
)
from perp_quant.config import load_constitution, load_venue
from perp_quant.data.schema import PerpPanel


def _make_flat_panel(T: int = 30, N: int = 4, funding_val: float = 0.001, funding_every: int = 2) -> PerpPanel:
    ts = 1_700_000_000_000 + np.arange(T, dtype=np.int64) * 4 * 3600 * 1000
    base_syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "AVAXUSDT", "LINKUSDT", "ARBUSDT", "OPUSDT"]
    symbols = [base_syms[i] if i < len(base_syms) else f"ALT{i}USDT" for i in range(N)]
    close = np.full((T, N), 100.0, dtype=np.float64)
    qv = np.full((T, N), 20_000_000.0, dtype=np.float64)
    fr = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        if t % funding_every == 0:
            # Make first half positive funding, second half negative funding
            fr[t, : N // 2] = funding_val
            fr[t, N // 2 :] = -funding_val
    return PerpPanel(
        timestamps=ts,
        symbols=symbols,
        open=close.copy(),
        high=close.copy(),
        low=close.copy(),
        close=close.copy(),
        mark_price=close.copy(),
        mark_low=close.copy(),
        mark_high=close.copy(),
        volume=qv / close,
        quote_volume=qv,
        funding_rate=fr,
        open_interest=qv * 2.0,
        basis=np.zeros((T, N)),
        is_listed=np.ones((T, N), dtype=bool),
    )


def test_exact_funding_settlement_binance_vs_hyperliquid() -> None:
    const = load_constitution()
    # Constant factor: long coins with negative funding (second half), short positive funding (first half)
    # => receives funding EVERY settlement bar!
    T, N = 20, 4
    scores = np.tile(np.array([-1.0, -1.0, 1.0, 1.0]), (T, 1))

    # Binance 8h funding (every 2nd 4h bar)
    panel_bn = _make_flat_panel(T=T, N=N, funding_val=0.002, funding_every=2)
    res_bn = run_cross_sectional_backtest(
        scores, panel_bn, load_venue("BINANCE"), const, cost_multiplier=0.0, min_active_symbols=2
    )
    # Verify dollar-neutral weights sum to 0 and gross <= max_gross_leverage
    np.testing.assert_allclose(np.sum(res_bn.weights, axis=1), 0.0, atol=1e-9)
    assert np.all(np.sum(np.abs(res_bn.weights), axis=1) <= const.portfolio.max_gross_leverage + 1e-9)
    # Exact check on settled bars: f_pnl = -dot(w, funding_rate) = +gross_lev * 0.002
    settled_bars = [t for t in range(1, T) if t % 2 == 0]
    for t in settled_bars:
        gross = float(np.sum(np.abs(res_bn.weights[t])))
        assert gross > 0
        np.testing.assert_allclose(res_bn.funding_pnl[t], gross * 0.002, rtol=1e-6)
    unsettled_bars = [t for t in range(1, T) if t % 2 != 0]
    for t in unsettled_bars:
        assert res_bn.funding_pnl[t] == 0.0

    # Hourly funding settlement verification using a custom Binance VenueConfig
    venue_1h = load_venue("BINANCE").model_copy(update={"funding_interval_hours": 1})
    panel_1h = _make_flat_panel(T=T, N=N, funding_val=0.001, funding_every=1)
    res_1h = run_cross_sectional_backtest(
        scores, panel_1h, venue_1h, const, cost_multiplier=0.0, min_active_symbols=2
    )
    assert np.all(res_1h.funding_pnl[1:] > 0.0)


def test_elevated_2x_cost_strictly_reduces_pnl() -> None:
    const = load_constitution()
    venue = load_venue("BINANCE")
    T, N = 40, 6
    panel = _make_flat_panel(T=T, N=N, funding_val=0.0)
    rng = np.random.default_rng(1)
    scores = rng.standard_normal((T, N))

    r1 = run_cross_sectional_backtest(scores, panel, venue, const, cost_multiplier=1.0, min_active_symbols=2)
    r2 = run_cross_sectional_backtest(scores, panel, venue, const, cost_multiplier=2.0, min_active_symbols=2)

    assert np.sum(r1.fee_slippage_cost) > 0
    np.testing.assert_allclose(np.sum(r2.fee_slippage_cost), 2.0 * np.sum(r1.fee_slippage_cost), rtol=1e-9)
    assert np.sum(r2.net_returns) < np.sum(r1.net_returns)


def test_mark_price_liquidation_triggers_even_if_close_recovers() -> None:
    const = load_constitution().model_copy(deep=True)
    const.portfolio.max_gross_leverage = 10.0
    const.portfolio.max_single_weight = 1.0
    const.portfolio.target_annual_vol = 4.0
    venue = load_venue("BINANCE")

    T, N = 20, 4
    panel = _make_flat_panel(T=T, N=N, funding_val=0.0)
    # Tiny price oscillation on bars 0..9 so vol-targeting activates (lev scales up to 10x)
    for t in range(1, 10):
        delta = 0.0005 if t % 2 == 0 else -0.0005
        panel.close[t, 2:] = 100.0 * (1.0 + delta)
    # Dual-sided mark wick: -90% drop on LONG leg + +25% squeeze on SHORT leg while close stays 100.0
    panel.mark_low[10, 2:] = 10.0
    panel.mark_high[10, :2] = 125.0
    scores = np.tile(np.array([-1.0, -1.0, 1.0, 1.0]), (T, 1))

    res = run_cross_sectional_backtest(scores, panel, venue, const, cost_multiplier=1.0, min_active_symbols=2)
    assert res.liquidations >= 1
    assert np.all(res.weights[11:] == 0.0)


def test_pit_mask_excludes_illiquid_and_delisted_symbols() -> None:
    const = load_constitution()
    venue = load_venue("BINANCE")
    T, N = 25, 5
    panel = _make_flat_panel(T=T, N=N, funding_val=0.0)
    panel.symbols.append("DEADUSDT")
    # Expand arrays to 6 columns; DEADUSDT is illiquid & gets NaN closes after bar 10
    dead_close = np.full((T, 1), 1.0)
    dead_close[10:, 0] = np.nan
    dead_qv = np.full((T, 1), 50_000.0)  # Below min_24h_quote_volume_usd
    dead_listed = np.ones((T, 1), dtype=bool)
    dead_listed[10:, 0] = False

    panel = PerpPanel(
        timestamps=panel.timestamps,
        symbols=panel.symbols,
        open=np.hstack([panel.open, dead_close]),
        high=np.hstack([panel.high, dead_close]),
        low=np.hstack([panel.low, dead_close]),
        close=np.hstack([panel.close, dead_close]),
        mark_price=np.hstack([panel.mark_price, dead_close]),
        mark_low=np.hstack([panel.mark_low, dead_close]),
        mark_high=np.hstack([panel.mark_high, dead_close]),
        volume=np.hstack([panel.volume, dead_qv]),
        quote_volume=np.hstack([panel.quote_volume, dead_qv]),
        funding_rate=np.hstack([panel.funding_rate, np.zeros((T, 1))]),
        open_interest=np.hstack([panel.open_interest, dead_qv]),
        basis=np.hstack([panel.basis, np.zeros((T, 1))]),
        is_listed=np.hstack([panel.is_listed, dead_listed]),
    )
    scores = np.tile(np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 999.0]), (T, 1))
    res = run_cross_sectional_backtest(scores, panel, venue, const, min_active_symbols=2)

    assert np.all(np.isfinite(res.equity_curve))
    assert np.all(res.weights[:, -1] == 0.0)  # DEADUSDT never traded


def test_daily_rebalance_cadence_zero_intermediate_turnover() -> None:
    const = load_constitution().model_copy(deep=True)
    const.portfolio.rebalance_every_bars = 6
    venue = load_venue("BINANCE")
    T, N = 36, 6
    panel = _make_flat_panel(T=T, N=N, funding_val=0.0)
    rng = np.random.default_rng(7)
    # Vary prices slightly so rolling volatility changes on every bar
    rets = rng.normal(0.0, 0.01, size=(T, N))
    for t in range(1, T):
        panel.close[t] = panel.close[t - 1] * (1.0 + rets[t])
    scores = rng.standard_normal((T, N))

    res = run_cross_sectional_backtest(scores, panel, venue, const, cost_multiplier=1.0, min_active_symbols=2)

    rebal_turnover = [res.turnover[t] for t in range(1, T) if (t - 1) % 6 == 0]
    inter_turnover = [res.turnover[t] for t in range(1, T) if (t - 1) % 6 != 0]
    assert any(tv > 0.0 for tv in rebal_turnover)
    assert all(tv == 0.0 for tv in inter_turnover)


def test_inverse_vol_weighting_downweights_high_vol_asset() -> None:
    const = load_constitution().model_copy(deep=True)
    const.portfolio.weighting_scheme = "inverse_vol"
    const.portfolio.asset_vol_lookback_bars = 30
    const.portfolio.max_single_weight = 0.40
    const.portfolio.long_short_quantile = 0.40
    venue = load_venue("BINANCE")

    T, N = 80, 10
    panel = _make_flat_panel(T=T, N=N, funding_val=0.0)
    rng = np.random.default_rng(123)
    # Peers have ~1% bar std; asset 9 (top long score) has ~4% bar std
    scales = np.full(N, 0.01)
    scales[9] = 0.04
    rets = rng.normal(0.0, scales, size=(T, N))
    for t in range(1, T):
        panel.close[t] = np.maximum(1.0, panel.close[t - 1] * (1.0 + rets[t]))
        panel.mark_price[t] = panel.close[t]
        panel.mark_low[t] = panel.close[t] * 0.99
        panel.mark_high[t] = panel.close[t] * 1.01

    vols = compute_causal_asset_vols(panel.ret_1, lookback=30)
    assert np.all(np.isfinite(vols))
    scores_row = np.arange(N, dtype=np.float64)  # Long leg: indices 6,7,8,9; Short leg: 0,1,2,3
    valid_row = np.ones(N, dtype=bool)
    w = _normalize_dollar_neutral_weights(
        scores_row,
        valid_row,
        quantile=0.40,
        max_single_weight=0.40,
        min_active_symbols=6,
        asset_vols=vols[-1],
    )

    peer_med = float(np.median(w[6:9]))
    assert w[9] > 0.0
    assert w[9] < 0.5 * peer_med
    assert abs(float(np.sum(np.maximum(w, 0.0))) - float(np.sum(np.maximum(-w, 0.0)))) < 1e-9
    assert abs(float(np.sum(np.abs(w))) - 1.0) < 1e-9

    scores = np.tile(scores_row, (T, 1))
    res = run_cross_sectional_backtest(scores, panel, venue, const, min_active_symbols=6)
    assert np.all(np.isfinite(res.equity_curve))
    assert np.all(np.isfinite(res.weights))

