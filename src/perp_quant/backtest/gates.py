"""Non-overridable conjunction of absolute statistical & risk gates for perpetual strategies."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from perp_quant.backtest.engine import PerpBacktestResult
from perp_quant.backtest.metrics import (
    btc_beta_attribution,
    compute_annualized_sharpe,
    compute_deflated_sharpe_ratio,
    compute_max_drawdown,
    max_library_correlation,
    regime_pnl_breakdown,
    weekly_cluster_bootstrap_ci,
)
from perp_quant.config import ConstitutionConfig

StageType = Literal["discovery", "validation", "holdout"]


class GateVerdict(BaseModel):
    passed: bool
    stage: StageType
    failed_gates: list[str] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
    regime_breakdown: dict[str, dict[str, float]] = Field(default_factory=dict)
    weakest_margin: float = 0.0


def evaluate_gates(
    base_result: PerpBacktestResult,
    elevated_result: PerpBacktestResult,
    stage: StageType,
    n_trials: int,
    constitution: ConstitutionConfig,
    library_returns: dict[str, np.ndarray] | None = None,
    bootstrap_alpha_override: float | None = None,
    trial_sharpe_std: float | None = None,
    seed: int = 42,
) -> GateVerdict:
    """Evaluate conjunction of ALL absolute gates. Any single failure rejects the candidate."""
    g = constitution.gates
    bpy = constitution.bars_per_year
    alpha = bootstrap_alpha_override if bootstrap_alpha_override is not None else g.bootstrap_ci_alpha

    if stage == "discovery":
        min_sharpe = g.min_net_sharpe_discovery
        min_bars = g.min_bars_discovery
    elif stage == "validation":
        min_sharpe = g.min_net_sharpe_validation
        min_bars = g.min_bars_validation
    else:
        min_sharpe = max(0.3, g.min_net_sharpe_validation * 0.6)
        min_bars = g.min_bars_holdout

    base_net_pnl = float(np.sum(base_result.net_returns))
    base_sharpe = compute_annualized_sharpe(base_result.net_returns, bpy)
    max_dd = compute_max_drawdown(base_result.equity_curve)
    elev_net_pnl = float(np.sum(elevated_result.net_returns))
    elev_sharpe = compute_annualized_sharpe(elevated_result.net_returns, bpy)

    boot_lb_mean, boot_lb_sharpe = weekly_cluster_bootstrap_ci(
        base_result.net_returns,
        base_result.timestamps,
        n_resamples=g.bootstrap_resamples,
        alpha=alpha,
        seed=seed,
        bars_per_year=bpy,
    )

    btc_beta, btc_resid = btc_beta_attribution(base_result.net_returns, base_result.btc_returns)
    resid_lb_mean, resid_lb_sharpe = weekly_cluster_bootstrap_ci(
        btc_resid,
        base_result.timestamps,
        n_resamples=g.bootstrap_resamples,
        alpha=alpha,
        seed=seed + 1,
        bars_per_year=bpy,
    )

    regimes = regime_pnl_breakdown(base_result.net_returns, base_result.btc_returns, bars_per_year=bpy)
    max_regime_share = max((v["share"] for v in regimes.values()), default=1.0)

    dsr_prob = compute_deflated_sharpe_ratio(
        base_result.net_returns,
        n_trials=max(1, n_trials),
        trial_sharpe_std=trial_sharpe_std,
        bars_per_year=bpy,
    )

    lib_corr = max_library_correlation(base_result.net_returns, library_returns)
    funding_total = float(np.sum(base_result.funding_pnl))
    cost_total = float(np.sum(base_result.fee_slippage_cost))
    avg_turnover = float(np.mean(base_result.turnover))

    failed: list[str] = []
    margins: list[float] = []

    def check(condition: bool, name: str, margin: float) -> None:
        margins.append(float(margin))
        if not condition:
            failed.append(name)

    check(
        base_result.bars_traded >= min_bars,
        f"min_bars ({base_result.bars_traded} < {min_bars})",
        (base_result.bars_traded - min_bars) / max(1, min_bars),
    )
    check(
        base_result.liquidations <= g.max_liquidations,
        f"liquidations ({base_result.liquidations} > {g.max_liquidations})",
        float(g.max_liquidations - base_result.liquidations),
    )
    check(
        base_net_pnl > 0.0,
        f"base_net_pnl ({base_net_pnl:.4f} <= 0)",
        base_net_pnl,
    )
    check(
        base_sharpe >= min_sharpe,
        f"base_net_sharpe ({base_sharpe:.3f} < {min_sharpe:.3f})",
        base_sharpe - min_sharpe,
    )
    check(
        elev_net_pnl > 0.0 and elev_sharpe > 0.0,
        f"elevated_2x_cost (pnl={elev_net_pnl:.4f}, sr={elev_sharpe:.3f})",
        min(elev_net_pnl, elev_sharpe),
    )
    check(
        boot_lb_mean > 0.0,
        f"weekly_bootstrap_lb ({boot_lb_mean:.6f} <= 0)",
        boot_lb_mean * 1000.0,
    )
    check(
        abs(btc_beta) <= g.max_abs_btc_beta,
        f"btc_beta ({btc_beta:.3f}, max={g.max_abs_btc_beta:.3f})",
        g.max_abs_btc_beta - abs(btc_beta),
    )
    check(
        resid_lb_mean > 0.0,
        f"btc_residual_bootstrap_lb ({resid_lb_mean:.6f} <= 0)",
        resid_lb_mean * 1000.0,
    )
    check(
        max_regime_share <= g.max_single_regime_pnl_share,
        f"regime_concentration ({max_regime_share:.3f} > {g.max_single_regime_pnl_share:.3f})",
        g.max_single_regime_pnl_share - max_regime_share,
    )
    check(
        dsr_prob >= g.min_dsr_prob,
        f"dsr_prob ({dsr_prob:.3f} < {g.min_dsr_prob:.3f}, n_trials={n_trials})",
        dsr_prob - g.min_dsr_prob,
    )
    check(
        lib_corr <= constitution.dsl.max_factor_corr_with_library,
        f"library_corr ({lib_corr:.3f} > {constitution.dsl.max_factor_corr_with_library:.3f})",
        constitution.dsl.max_factor_corr_with_library - lib_corr,
    )

    metrics = {
        "base_net_pnl": base_net_pnl,
        "base_net_sharpe": base_sharpe,
        "max_drawdown": max_dd,
        "elevated_net_pnl": elev_net_pnl,
        "elevated_net_sharpe": elev_sharpe,
        "weekly_bootstrap_lb_mean": boot_lb_mean,
        "weekly_bootstrap_lb_sharpe": boot_lb_sharpe,
        "btc_beta": btc_beta,
        "btc_residual_lb_mean": resid_lb_mean,
        "btc_residual_lb_sharpe": resid_lb_sharpe,
        "max_single_regime_pnl_share": max_regime_share,
        "dsr_prob": dsr_prob,
        "library_corr": lib_corr,
        "liquidations": float(base_result.liquidations),
        "bars_traded": float(base_result.bars_traded),
        "funding_pnl": funding_total,
        "cost_total": cost_total,
        "avg_turnover": avg_turnover,
        "n_trials": float(n_trials),
    }

    return GateVerdict(
        passed=len(failed) == 0,
        stage=stage,
        failed_gates=failed,
        metrics=metrics,
        regime_breakdown=regimes,
        weakest_margin=min(margins) if margins else 0.0,
    )
