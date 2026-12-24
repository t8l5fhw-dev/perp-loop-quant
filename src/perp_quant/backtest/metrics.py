"""Honest statistical evaluation metrics: DSR, CSCV/PBO, weekly cluster bootstrap, BTC beta, regime attribution."""

from __future__ import annotations

from datetime import UTC, datetime
from itertools import combinations

import numpy as np
from scipy.stats import kurtosis, norm, skew

EULER_MASCHERONI = 0.5772156649015329


def compute_annualized_sharpe(returns: np.ndarray, bars_per_year: int) -> float:
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd < 1e-12:
        return 0.0
    return float(np.mean(r) / sd * np.sqrt(bars_per_year))


def compute_max_drawdown(equity_curve: np.ndarray) -> float:
    eq = np.asarray(equity_curve, dtype=np.float64)
    if len(eq) == 0:
        return 0.0
    running_max = np.maximum.accumulate(np.maximum(eq, 1e-12))
    dd = 1.0 - eq / running_max
    return float(np.max(dd))


def compute_deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int,
    trial_sharpe_std: float | None = None,
    bars_per_year: int = 365 * 6,
) -> float:
    """Compute Deflated Sharpe Ratio probability (Bailey & Lopez de Prado, 2014).

    Returns probability in [0, 1] that the true Sharpe exceeds the expected maximum
    Sharpe achieved purely by chance across `n_trials` independent searches.
    """
    r = np.asarray(returns, dtype=np.float64)
    r = r[np.isfinite(r)]
    T = len(r)
    if T < 10:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd < 1e-12:
        return 0.0

    # Per-bar Sharpe ratio (unannualized) for exact formula
    sr_bar = float(np.mean(r) / sd)
    skew_r = float(skew(r)) if T >= 3 else 0.0
    kurt_r = float(kurtosis(r, fisher=False)) if T >= 4 else 3.0  # Pearson kurtosis (normal=3)

    # Expected maximum Sharpe across n_trials (in per-bar units)
    m = max(1, int(n_trials))
    if m == 1:
        sr_star = 0.0
    else:
        # Standard deviation of trial Sharpes (per-bar units)
        if trial_sharpe_std is not None and trial_sharpe_std > 1e-8:
            sig_sr = float(trial_sharpe_std) / np.sqrt(bars_per_year)
        else:
            # Theoretical sampling variance of Sharpe under null
            sig_sr = 1.0 / np.sqrt(max(1, T - 1))
        z1 = float(norm.ppf(1.0 - 1.0 / m))
        z2 = float(norm.ppf(1.0 - 1.0 / (m * np.e)))
        sr_star = sig_sr * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)

    denom_sq = 1.0 - skew_r * sr_bar + ((kurt_r - 1.0) / 4.0) * (sr_bar**2)
    denom_sq = max(denom_sq, 1e-8)
    z = (sr_bar - sr_star) * np.sqrt(T - 1) / np.sqrt(denom_sq)
    return float(norm.cdf(z))


def compute_cscv_pbo(returns_matrix: np.ndarray, n_partitions: int = 8) -> float:
    """Combinatorially Symmetric Cross-Validation Probability of Backtest Overfitting (PBO).

    returns_matrix: shape (T, M) where M is number of candidate strategies evaluated.
    Returns estimated probability in [0, 1] that the IS-best strategy ranks below median OOS.
    """
    mat = np.asarray(returns_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] < 2 or mat.shape[0] < n_partitions * 4:
        return 0.5
    S = n_partitions if n_partitions % 2 == 0 else n_partitions - 1
    S = max(4, S)
    T, M = mat.shape
    chunk_size = T // S
    chunks = [mat[i * chunk_size : (i + 1) * chunk_size] for i in range(S)]

    overfit_count = 0
    total = 0
    for is_idx in combinations(range(S), S // 2):
        oos_idx = [i for i in range(S) if i not in is_idx]
        is_data = np.vstack([chunks[i] for i in is_idx])
        oos_data = np.vstack([chunks[i] for i in oos_idx])

        is_std = np.std(is_data, axis=0, ddof=1)
        is_sr = np.where(is_std > 1e-12, np.mean(is_data, axis=0) / np.maximum(is_std, 1e-12), -1e9)
        best_m = int(np.argmax(is_sr))

        oos_std = np.std(oos_data, axis=0, ddof=1)
        oos_sr = np.where(
            oos_std > 1e-12, np.mean(oos_data, axis=0) / np.maximum(oos_std, 1e-12), -1e9
        )
        # Rank of IS-best strategy in OOS (relative percentile)
        rank = float(np.sum(oos_sr < oos_sr[best_m])) + 0.5 * float(
            np.sum(oos_sr == oos_sr[best_m])
        )
        rel_rank = rank / M
        if rel_rank <= 0.5:
            overfit_count += 1
        total += 1

    return float(overfit_count / total) if total > 0 else 0.5


def weekly_cluster_bootstrap_ci(
    returns: np.ndarray,
    timestamps: np.ndarray,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    bars_per_year: int = 365 * 6,
) -> tuple[float, float]:
    """Group returns by ISO year-week and bootstrap weeks with replacement.

    Returns (lower_bound_mean_bar_return, lower_bound_annualized_sharpe).
    """
    r = np.asarray(returns, dtype=np.float64)
    ts = np.asarray(timestamps, dtype=np.int64)
    if len(r) < 10:
        return (0.0, 0.0)

    week_buckets: dict[tuple[int, int], list[float]] = {}
    for val, t_ms in zip(r, ts):
        if not np.isfinite(val):
            continue
        dt = datetime.fromtimestamp(int(t_ms) / 1000.0, tz=UTC)
        iso = dt.isocalendar()
        key = (iso.year, iso.week)
        week_buckets.setdefault(key, []).append(float(val))

    if len(week_buckets) < 3:
        return (0.0, 0.0)

    week_sums = np.array([sum(v) for v in week_buckets.values()], dtype=np.float64)
    week_counts = np.array([len(v) for v in week_buckets.values()], dtype=np.float64)
    # Approximate weekly return std via individual bar contributions using week mean
    week_means = week_sums / np.maximum(week_counts, 1.0)
    n_weeks = len(week_means)

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_resamples, dtype=np.float64)
    boot_sharpes = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n_weeks, size=n_weeks)
        sample_sums = week_sums[idx]
        sample_cnts = week_counts[idx]
        total_cnt = float(np.sum(sample_cnts))
        w_m = float(np.sum(sample_sums) / max(total_cnt, 1.0))
        boot_means[i] = w_m
        wk_std = float(np.std(sample_sums, ddof=1))
        wk_mean = float(np.mean(sample_sums))
        boot_sharpes[i] = (wk_mean / wk_std * np.sqrt(52.0)) if wk_std > 1e-12 else 0.0

    lb_mean = float(np.quantile(boot_means, alpha))
    lb_sharpe = float(np.quantile(boot_sharpes, alpha))
    return (lb_mean, lb_sharpe)


def btc_beta_attribution(
    strategy_returns: np.ndarray,
    btc_returns: np.ndarray,
) -> tuple[float, np.ndarray]:
    """OLS regression of strategy returns on BTC returns: returns (beta, residual_returns)."""
    y = np.asarray(strategy_returns, dtype=np.float64)
    x = np.asarray(btc_returns, dtype=np.float64)
    mask = np.isfinite(y) & np.isfinite(x)
    if np.sum(mask) < 10:
        return (0.0, y.copy())
    xm = x[mask] - np.mean(x[mask])
    ym = y[mask] - np.mean(y[mask])
    var_x = float(np.var(xm, ddof=1))
    if var_x < 1e-12:
        return (0.0, y.copy())
    cov_xy = float(np.cov(xm, ym, ddof=1)[0, 1])
    beta = cov_xy / var_x
    residuals = y - beta * x
    return (float(beta), residuals)


def regime_pnl_breakdown(
    strategy_returns: np.ndarray,
    btc_returns: np.ndarray,
    bars_per_year: int = 365 * 6,
    trend_window: int = 60,
) -> dict[str, dict[str, float]]:
    """Split timeline into bear, chop, and bull regimes via BTC trailing return tertiles."""
    r = np.asarray(strategy_returns, dtype=np.float64)
    b = np.asarray(btc_returns, dtype=np.float64)
    T = len(r)
    if T < 12:
        return {"bear": {"pnl": 0.0, "share": 0.0, "sharpe": 0.0}, "chop": {"pnl": 0.0, "share": 0.0, "sharpe": 0.0}, "bull": {"pnl": 0.0, "share": 0.0, "sharpe": 0.0}}

    w = min(trend_window, max(6, T // 6))
    trailing = np.zeros(T, dtype=np.float64)
    csum = np.cumsum(np.insert(np.where(np.isfinite(b), b, 0.0), 0, 0.0))
    for t in range(T):
        start = max(0, t - w + 1)
        trailing[t] = csum[t + 1] - csum[start]

    q1, q2 = np.quantile(trailing, [1.0 / 3.0, 2.0 / 3.0])
    masks = {
        "bear": trailing <= q1,
        "chop": (trailing > q1) & (trailing < q2),
        "bull": trailing >= q2,
    }

    total_pos_pnl = sum(max(0.0, float(np.sum(r[m]))) for m in masks.values())
    out: dict[str, dict[str, float]] = {}
    for name, m in masks.items():
        seg = r[m]
        pnl = float(np.sum(seg))
        share = (max(0.0, pnl) / total_pos_pnl) if total_pos_pnl > 1e-12 else 0.0
        sr = compute_annualized_sharpe(seg, bars_per_year)
        out[name] = {"pnl": pnl, "share": share, "sharpe": sr, "bars": float(np.sum(m))}
    return out


def max_library_correlation(
    strategy_returns: np.ndarray,
    library_returns: dict[str, np.ndarray] | None,
) -> float:
    """Max absolute Pearson correlation against already-admitted library strategies."""
    if not library_returns:
        return 0.0
    y = np.asarray(strategy_returns, dtype=np.float64)
    max_corr = 0.0
    for lib_r in library_returns.values():
        x = np.asarray(lib_r, dtype=np.float64)
        n = min(len(y), len(x))
        if n < 10:
            continue
        ys = y[:n]
        xs = x[:n]
        mask = np.isfinite(ys) & np.isfinite(xs)
        if np.sum(mask) < 10:
            continue
        if np.std(ys[mask]) < 1e-12 or np.std(xs[mask]) < 1e-12:
            continue
        corr = abs(float(np.corrcoef(ys[mask], xs[mask])[0, 1]))
        if np.isfinite(corr) and corr > max_corr:
            max_corr = corr
    return max_corr
