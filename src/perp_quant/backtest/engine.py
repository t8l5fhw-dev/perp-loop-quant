"""Vectorized perpetual futures cross-sectional backtest engine.

Models:
  - Strictly causal lag-1 execution (signal at bar t applied to return over t -> t+1)
  - PIT liquidity & listing mask
  - Dollar-neutral long/short quantile weighting with single-name cap
  - Volatility-targeted leverage scaling (capped by max_gross_leverage)
  - Exact funding rate settlement on exchange boundaries
  - Taker fee + slippage turnover costs with elevated cost multiplier
  - Mark-price worst intra-bar excursion liquidation check
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from perp_quant.config import ConstitutionConfig, VenueConfig
from perp_quant.data.schema import PerpPanel
from perp_quant.dsl.validator import compile_and_eval


@dataclass
class PerpBacktestResult:
    net_returns: np.ndarray
    gross_returns: np.ndarray
    funding_pnl: np.ndarray
    fee_slippage_cost: np.ndarray
    equity_curve: np.ndarray
    turnover: np.ndarray
    weights: np.ndarray  # effective weights applied at bar t (shape T, N)
    btc_returns: np.ndarray
    timestamps: np.ndarray
    liquidations: int
    bars_traded: int
    active_mask: np.ndarray  # bool (T, N)


def build_pit_tradable_mask(
    panel: PerpPanel,
    constitution: ConstitutionConfig,
) -> np.ndarray:
    """Strictly causal PIT tradable mask using rolling 24h quote volume."""
    T, N = panel.shape
    bars_per_day = max(1, int(round(24.0 / constitution.bar_hours)))
    qv = np.where(np.isfinite(panel.quote_volume), panel.quote_volume, 0.0)
    rolling_24h = np.zeros((T, N), dtype=np.float64)
    csum = np.cumsum(np.vstack([np.zeros((1, N)), qv]), axis=0)
    for t in range(T):
        start = max(0, t - bars_per_day + 1)
        span = t - start + 1
        # Annualize partial first day up to 24h equivalent
        rolling_24h[t] = (csum[t + 1] - csum[start]) * (bars_per_day / span)

    valid_price = np.isfinite(panel.close) & (panel.close > 0)
    mask = (
        panel.is_listed
        & valid_price
        & (rolling_24h >= constitution.universe.min_24h_quote_volume_usd)
    )
    if constitution.portfolio.max_abs_funding_rate is not None:
        thresh = float(constitution.portfolio.max_abs_funding_rate)
        lb = int(constitution.portfolio.funding_guard_lookback_bars)
        abs_fr = np.where(np.isfinite(panel.funding_rate), np.abs(panel.funding_rate), 0.0)
        trailing_max_fr = np.zeros((T, N), dtype=np.float64)
        for t in range(T):
            start = max(0, t - lb + 1)
            trailing_max_fr[t] = np.max(abs_fr[start : t + 1], axis=0)
        mask = mask & (trailing_max_fr <= thresh)
    return mask


def compute_causal_asset_vols(ret_1: np.ndarray, lookback: int = 42) -> np.ndarray:
    """Compute strictly causal rolling per-asset return std (data <= t only)."""
    T, N = ret_1.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        start = max(0, t - lookback + 1)
        win = ret_1[start : t + 1]
        finite = np.isfinite(win)
        cnt = np.sum(finite, axis=0)
        mean = np.sum(np.where(finite, win, 0.0), axis=0) / np.maximum(cnt, 1)
        diff = np.where(finite, win - mean[None, :], 0.0)
        var = np.sum(diff * diff, axis=0) / np.maximum(cnt - 1, 1)
        sd = np.sqrt(np.maximum(var, 0.0))
        valid = (cnt >= 3) & np.isfinite(sd) & (sd > 1e-6)
        row = np.where(valid, sd, np.nan)
        if np.any(valid):
            med_v = float(np.median(row[valid]))
        else:
            med_v = 0.02
        out[t] = np.where(valid, row, med_v)
    return out


def _normalize_dollar_neutral_weights(
    scores_row: np.ndarray,
    valid_row: np.ndarray,
    quantile: float,
    max_single_weight: float,
    min_active_symbols: int,
    asset_vols: np.ndarray | None = None,
) -> np.ndarray:
    """Convert cross-sectional scores into dollar-neutral weights with sum(|w|) <= 1."""
    N = len(scores_row)
    w = np.zeros(N, dtype=np.float64)
    mask = valid_row & np.isfinite(scores_row)
    idx = np.flatnonzero(mask)
    if len(idx) < max(2, min_active_symbols):
        return w

    vals = scores_row[idx]
    # Guard against flat cross-section
    if float(np.std(vals)) < 1e-12:
        return w

    # Select top/bottom quantile buckets; guarantee at least 1 per side
    k = max(1, int(round(len(idx) * quantile)))
    k = min(k, len(idx) // 2)
    order = np.argsort(vals, kind="mergesort")
    short_idx = idx[order[:k]]
    long_idx = idx[order[-k:]]

    if asset_vols is None:
        # Equal-weight within legs, target +0.5 long / -0.5 short before leverage scaling
        w[long_idx] = 0.5 / len(long_idx)
        w[short_idx] = -0.5 / len(short_idx)
    else:
        active_vols = asset_vols[idx]
        finite_active = active_vols[np.isfinite(active_vols) & (active_vols > 0)]
        med_v = float(np.median(finite_active)) if finite_active.size > 0 else 0.02
        vol_floor = max(1e-4, 0.5 * med_v)

        v_l = np.where(
            np.isfinite(asset_vols[long_idx]) & (asset_vols[long_idx] > 0),
            asset_vols[long_idx],
            med_v,
        )
        inv_l = 1.0 / np.maximum(v_l, vol_floor)
        w[long_idx] = 0.5 * (inv_l / float(np.sum(inv_l)))

        v_s = np.where(
            np.isfinite(asset_vols[short_idx]) & (asset_vols[short_idx] > 0),
            asset_vols[short_idx],
            med_v,
        )
        inv_s = 1.0 / np.maximum(v_s, vol_floor)
        w[short_idx] = -0.5 * (inv_s / float(np.sum(inv_s)))

    # Cap per-symbol weight within unlevered unit-gross vector (scaled proportionally to max_single_weight)
    # Note: max_single_weight is enforced cleanly on effective weights after leverage scaling too.
    w = np.clip(w, -max_single_weight, max_single_weight)
    pos_sum = float(np.sum(np.maximum(w, 0.0)))
    neg_sum = float(np.sum(np.maximum(-w, 0.0)))
    if pos_sum > 1e-12 and neg_sum > 1e-12:
        leg = min(pos_sum, neg_sum)
        w = np.where(w > 0, w * (leg / pos_sum), w * (leg / neg_sum))
        gross = float(np.sum(np.abs(w)))
        if gross > 1e-12:
            w = w / gross
    else:
        w[:] = 0.0
    return w


def compute_time_series_weights(
    scores_row: np.ndarray,
    valid_row: np.ndarray,
    max_single_weight: float,
    min_active_symbols: int,
    asset_vols: np.ndarray | None = None,
) -> np.ndarray:
    """Convert directional time-series signals into risk-scaled weights with sum(|w|) <= 1."""
    N = len(scores_row)
    w = np.zeros(N, dtype=np.float64)
    mask = valid_row & np.isfinite(scores_row)
    idx = np.flatnonzero(mask)
    if len(idx) < max(2, min_active_symbols):
        return w

    signals = np.clip(scores_row[idx], -1.0, 1.0)
    if asset_vols is not None:
        active_vols = asset_vols[idx]
        finite_active = active_vols[np.isfinite(active_vols) & (active_vols > 0)]
        med_v = float(np.median(finite_active)) if finite_active.size > 0 else 0.02
        vol_floor = max(1e-4, 0.5 * med_v)
        v = np.where(
            np.isfinite(asset_vols[idx]) & (asset_vols[idx] > 0),
            asset_vols[idx],
            med_v,
        )
        raw = signals / np.maximum(v, vol_floor)
    else:
        raw = signals

    gross = float(np.sum(np.abs(raw)))
    if gross <= 1e-12:
        return w

    w[idx] = raw / gross
    w = np.clip(w, -max_single_weight, max_single_weight)
    gross_after = float(np.sum(np.abs(w)))
    if gross_after > 1.0:
        w = w / gross_after
    return w


def compute_sleeve_neutral_weights(
    scores_row: np.ndarray,
    valid_row: np.ndarray,
    symbols: list[str],
    asset_classes: dict[str, str] | None,
    sleeve_weights: dict[str, float] | None,
    quantile: float,
    max_single_weight: float,
    min_active_symbols: int,
    asset_vols: np.ndarray | None = None,
    portfolio_mode: str = "cross_sectional",
    sleeve_modes: dict[str, str] | None = None,
) -> np.ndarray:
    """Compute per-sleeve weights (dollar-neutral CS or directional time-series CTA)."""
    if not sleeve_weights or not asset_classes:
        if portfolio_mode == "time_series":
            return compute_time_series_weights(
                scores_row,
                valid_row,
                max_single_weight=max_single_weight,
                min_active_symbols=min_active_symbols,
                asset_vols=asset_vols,
            )
        return _normalize_dollar_neutral_weights(
            scores_row,
            valid_row,
            quantile=quantile,
            max_single_weight=max_single_weight,
            min_active_symbols=min_active_symbols,
            asset_vols=asset_vols,
        )

    N = len(scores_row)
    w = np.zeros(N, dtype=np.float64)
    active_share = 0.0
    active_sleeves: list[str] = []
    for sleeve, raw_share in sleeve_weights.items():
        share = float(raw_share)
        if share <= 0.0:
            continue
        sleeve_mask = valid_row & np.array(
            [asset_classes.get(sym, "crypto") == sleeve for sym in symbols], dtype=bool
        )
        n_active = int(np.sum(sleeve_mask))
        if n_active < 2:
            continue
        sleeve_cap = min(1.0, max_single_weight / max(share, 1e-6))
        mode = (sleeve_modes or {}).get(sleeve, portfolio_mode)
        if mode == "time_series":
            sw = compute_time_series_weights(
                scores_row,
                sleeve_mask,
                max_single_weight=sleeve_cap,
                min_active_symbols=min(4, max(2, n_active)),
                asset_vols=asset_vols,
            )
        else:
            sw = _normalize_dollar_neutral_weights(
                scores_row,
                sleeve_mask,
                quantile=quantile,
                max_single_weight=sleeve_cap,
                min_active_symbols=min(4, max(2, n_active)),
                asset_vols=asset_vols,
            )
        if float(np.sum(np.abs(sw))) > 1e-9:
            w += sw * share
            active_share += share
            active_sleeves.append(sleeve)

    if active_share <= 1e-9:
        return np.zeros(N, dtype=np.float64)

    w = w / active_share
    w = np.clip(w, -max_single_weight, max_single_weight)
    all_cross_sectional = all(
        (sleeve_modes or {}).get(s, portfolio_mode) == "cross_sectional" for s in active_sleeves
    )
    if all_cross_sectional:
        pos_sum = float(np.sum(np.maximum(w, 0.0)))
        neg_sum = float(np.sum(np.maximum(-w, 0.0)))
        if pos_sum > 1e-12 and neg_sum > 1e-12:
            leg = min(pos_sum, neg_sum)
            w = np.where(w > 0, w * (leg / pos_sum), w * (leg / neg_sum))
            gross = float(np.sum(np.abs(w)))
            if gross > 1e-12:
                w = w / gross
        else:
            w[:] = 0.0
    else:
        gross = float(np.sum(np.abs(w)))
        if gross > 1.0:
            w = w / gross
    return w


def eval_multi_sleeve_scores(
    panel: PerpPanel,
    pit_mask: np.ndarray,
    default_expr: str,
    asset_classes: dict[str, str] | None = None,
    sleeve_factors: dict[str, str] | None = None,
    max_ast_depth: int = 5,
    max_ast_nodes: int = 25,
) -> np.ndarray:
    """Evaluate factor expressions independently inside each asset-class sleeve's PIT mask."""
    if not sleeve_factors or not asset_classes:
        return compile_and_eval(
            default_expr,
            panel,
            pit_mask=pit_mask,
            max_ast_depth=max_ast_depth,
            max_ast_nodes=max_ast_nodes,
        )

    combined = np.full(panel.shape, np.nan, dtype=np.float64)
    sleeve_cols: dict[str, list[int]] = {}
    for j, sym in enumerate(panel.symbols):
        cls = asset_classes.get(sym, "crypto")
        sleeve_cols.setdefault(cls, []).append(j)

    for sleeve, cols in sleeve_cols.items():
        expr = sleeve_factors.get(sleeve) or default_expr
        sleeve_pit = np.zeros_like(pit_mask, dtype=bool)
        sleeve_pit[:, cols] = pit_mask[:, cols]
        s_scores = compile_and_eval(
            expr,
            panel,
            pit_mask=sleeve_pit,
            max_ast_depth=max_ast_depth,
            max_ast_nodes=max_ast_nodes,
        )
        combined[:, cols] = s_scores[:, cols]

    return combined


def run_cross_sectional_backtest(
    factor_scores: np.ndarray,
    panel: PerpPanel,
    venue_cfg: VenueConfig,
    constitution: ConstitutionConfig,
    cost_multiplier: float = 1.0,
    pit_mask: np.ndarray | None = None,
    min_active_symbols: int | None = None,
    asset_classes: dict[str, str] | None = None,
) -> PerpBacktestResult:
    """Run a strictly causal cross-sectional perp futures backtest."""
    T, N = panel.shape
    if factor_scores.shape != (T, N):
        raise ValueError(f"factor_scores shape {factor_scores.shape} != panel shape {(T, N)}")

    active_mask = pit_mask if pit_mask is not None else build_pit_tradable_mask(panel, constitution)
    min_syms = (
        min_active_symbols
        if min_active_symbols is not None
        else min(constitution.universe.min_active_symbols, max(2, N - 1))
    )

    ret_1 = np.where(np.isfinite(panel.ret_1), panel.ret_1, 0.0)
    btc_idx = panel.symbol_index(constitution.universe.btc_symbol)
    btc_returns = ret_1[:, btc_idx].copy() if btc_idx is not None else np.mean(ret_1, axis=1)

    funding_mat = np.where(np.isfinite(panel.funding_rate), panel.funding_rate, 0.0)
    prev_close = np.vstack([panel.close[0:1], panel.close[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        # Worst intra-bar mark excursions relative to previous close (entry/mark reference)
        mark_low_ret = np.where(
            np.isfinite(panel.mark_low) & np.isfinite(prev_close) & (prev_close > 0),
            panel.mark_low / prev_close - 1.0,
            0.0,
        )
        mark_high_ret = np.where(
            np.isfinite(panel.mark_high) & np.isfinite(prev_close) & (prev_close > 0),
            panel.mark_high / prev_close - 1.0,
            0.0,
        )

    asset_vols_mat = (
        compute_causal_asset_vols(panel.ret_1, lookback=constitution.portfolio.asset_vol_lookback_bars)
        if constitution.portfolio.weighting_scheme == "inverse_vol"
        else None
    )

    # Step 1: Compute target unlevered dollar-neutral weights at each bar t (using data <= t)
    unit_targets = np.zeros((T, N), dtype=np.float64)
    rebal = constitution.portfolio.rebalance_every_bars
    last_target = np.zeros(N, dtype=np.float64)
    for t in range(T):
        if t % rebal == 0:
            last_target = compute_sleeve_neutral_weights(
                factor_scores[t],
                active_mask[t],
                symbols=panel.symbols,
                asset_classes=asset_classes,
                sleeve_weights=constitution.portfolio.sleeve_weights,
                quantile=constitution.portfolio.long_short_quantile,
                max_single_weight=constitution.portfolio.max_single_weight,
                min_active_symbols=min_syms,
                asset_vols=(asset_vols_mat[t] if asset_vols_mat is not None else None),
                portfolio_mode=constitution.portfolio.portfolio_mode,
                sleeve_modes=constitution.portfolio.sleeve_modes,
            )
        unit_targets[t] = last_target

    enforce_neutral = (
        constitution.portfolio.portfolio_mode == "cross_sectional"
        and not any(m == "time_series" for m in constitution.portfolio.sleeve_modes.values())
    )

    # Step 2: Simulate strictly causal execution: weights chosen at t-1 apply to bar t
    gross_returns = np.zeros(T, dtype=np.float64)
    funding_pnl = np.zeros(T, dtype=np.float64)
    fee_slippage_cost = np.zeros(T, dtype=np.float64)
    turnover = np.zeros(T, dtype=np.float64)
    eff_weights = np.zeros((T, N), dtype=np.float64)
    equity_curve = np.ones(T, dtype=np.float64)

    unit_cost_rate = venue_cfg.round_trip_taker_cost_rate * cost_multiplier
    vol_lookback = constitution.portfolio.vol_lookback_bars
    target_bar_vol = constitution.portfolio.target_annual_vol / np.sqrt(constitution.bars_per_year)
    max_lev = constitution.portfolio.max_gross_leverage
    max_w = constitution.portfolio.max_single_weight
    mmr = venue_cfg.maintenance_margin_rate

    unit_port_rets = np.zeros(T, dtype=np.float64)
    prev_w = np.zeros(N, dtype=np.float64)
    liquidations = 0
    halted = False
    bars_traded = 0

    for t in range(1, T):
        if halted:
            equity_curve[t] = equity_curve[t - 1]
            continue

        base_w = unit_targets[t - 1]
        unit_port_rets[t] = float(np.dot(base_w, ret_1[t]))

        is_rebalance_bar = (rebal == 1) or ((t - 1) % rebal == 0)
        if is_rebalance_bar:
            # Record hypothetical unlevered return strictly from prior bars for vol targeting
            if t >= 6:
                hist_slice = unit_port_rets[max(1, t - vol_lookback) : t]
                sigma = float(np.std(hist_slice, ddof=1)) if len(hist_slice) >= 3 else 0.0
            else:
                sigma = 0.0

            if sigma > 1e-8:
                lev = float(np.clip(target_bar_vol / sigma, 0.0, max_lev))
            else:
                lev = 1.0 if np.sum(np.abs(base_w)) > 0 else 0.0

            w_t = np.clip(base_w * lev, -max_w, max_w)
            if enforce_neutral:
                # Re-enforce dollar neutrality after single-name cap
                pos_sum = float(np.sum(np.maximum(w_t, 0.0)))
                neg_sum = float(np.sum(np.maximum(-w_t, 0.0)))
                if pos_sum > 1e-12 and neg_sum > 1e-12:
                    leg = min(pos_sum, neg_sum)
                    w_t = np.where(w_t > 0, w_t * (leg / pos_sum), w_t * (leg / neg_sum))
                else:
                    w_t = np.zeros(N, dtype=np.float64)
            else:
                gross_after = float(np.sum(np.abs(w_t)))
                if gross_after > max_lev and gross_after > 1e-12:
                    w_t = w_t * (max_lev / gross_after)
        else:
            # Hold previous weights between rebalances (closing any symbol that dropped out of PIT mask)
            w_t = np.where(active_mask[t - 1], prev_w, 0.0)

        gross_lev = float(np.sum(np.abs(w_t)))
        if gross_lev > 1e-9:
            bars_traded += 1

        eff_weights[t] = w_t

        # Mark-price intra-bar worst excursion liquidation check
        worst_ret_per_sym = np.where(w_t >= 0.0, mark_low_ret[t], mark_high_ret[t])
        worst_bar_pnl = float(np.dot(w_t, worst_ret_per_sym))
        # Liquidation triggers when equity buffer (1 + worst_bar_pnl) <= maintenance margin required
        if gross_lev > 1e-9 and (1.0 + worst_bar_pnl) <= (mmr * gross_lev):
            liquidations += 1
            loss = -max(0.0, 1.0 - mmr * gross_lev)
            gross_returns[t] = worst_bar_pnl
            net_r = max(-1.0, loss)
            equity_curve[t] = max(0.0, equity_curve[t - 1] * (1.0 + net_r))
            halted = True
            prev_w = np.zeros(N, dtype=np.float64)
            continue

        g_ret = float(np.dot(w_t, ret_1[t]))
        # Funding: positive funding rate => longs pay shorts (w > 0 pays, w < 0 receives)
        f_pnl = -float(np.dot(w_t, funding_mat[t]))
        turn = float(np.sum(np.abs(w_t - prev_w)))
        cost = turn * unit_cost_rate

        gross_returns[t] = g_ret
        funding_pnl[t] = f_pnl
        turnover[t] = turn
        fee_slippage_cost[t] = cost

        net_r = g_ret + f_pnl - cost
        equity_curve[t] = max(0.0, equity_curve[t - 1] * (1.0 + net_r))
        if equity_curve[t] <= mmr * gross_lev and gross_lev > 1e-9:
            liquidations += 1
            halted = True
            prev_w = np.zeros(N, dtype=np.float64)
        else:
            prev_w = w_t

    net_returns = gross_returns + funding_pnl - fee_slippage_cost
    return PerpBacktestResult(
        net_returns=net_returns,
        gross_returns=gross_returns,
        funding_pnl=funding_pnl,
        fee_slippage_cost=fee_slippage_cost,
        equity_curve=equity_curve,
        turnover=turnover,
        weights=eff_weights,
        btc_returns=btc_returns,
        timestamps=panel.timestamps.copy(),
        liquidations=liquidations,
        bars_traded=bars_traded,
        active_mask=active_mask,
    )
