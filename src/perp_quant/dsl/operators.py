"""Strictly causal vectorized NumPy operators for cross-sectional perpetual factors.

Look-ahead is structurally inexpressible: no negative lags, no forward slices, no indexing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

ALLOWED_FIELDS: frozenset[str] = frozenset(
    {
        "close",
        "open",
        "high",
        "low",
        "mark_price",
        "volume",
        "quote_volume",
        "funding_rate",
        "open_interest",
        "basis",
        "ret_1",
    }
)


def _ensure_2d(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return arr


def _shift_past(x: np.ndarray, lag: int) -> np.ndarray:
    if lag < 1:
        raise ValueError(f"Causal lag must be >= 1, got {lag}")
    out = np.full_like(x, np.nan, dtype=np.float64)
    if lag < x.shape[0]:
        out[lag:] = x[:-lag]
    return out


# ---------------- Time-series causal operators ----------------


def ts_mean(x: np.ndarray, w: int) -> np.ndarray:
    x = _ensure_2d(x)
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        start = max(0, t - w + 1)
        win = x[start : t + 1]
        cnt = np.sum(np.isfinite(win), axis=0)
        s = np.nansum(win, axis=0)
        valid = cnt >= min(w, max(1, w // 2))
        out[t] = np.where(valid, s / np.maximum(cnt, 1), np.nan)
    return out


def ts_sum(x: np.ndarray, w: int) -> np.ndarray:
    x = _ensure_2d(x)
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        start = max(0, t - w + 1)
        win = x[start : t + 1]
        cnt = np.sum(np.isfinite(win), axis=0)
        s = np.nansum(win, axis=0)
        out[t] = np.where(cnt >= 1, s, np.nan)
    return out


def ts_std(x: np.ndarray, w: int) -> np.ndarray:
    x = _ensure_2d(x)
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        start = max(0, t - w + 1)
        win = x[start : t + 1]
        cnt = np.sum(np.isfinite(win), axis=0)
        valid = cnt >= 2
        with np.errstate(all="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                sd = np.nanstd(win, axis=0, ddof=1)
        out[t] = np.where(valid & np.isfinite(sd), sd, np.nan)
    return out


def ts_zscore(x: np.ndarray, w: int) -> np.ndarray:
    m = ts_mean(x, w)
    s = ts_std(x, w)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(np.isfinite(s) & (s > 1e-12), (x - m) / s, 0.0)
    return np.where(np.isfinite(x) & np.isfinite(m), out, np.nan)


def ts_rank(x: np.ndarray, w: int) -> np.ndarray:
    x = _ensure_2d(x)
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        start = max(0, t - w + 1)
        win = x[start : t + 1]
        cur = x[t]
        finite_win = np.isfinite(win)
        cnt = np.sum(finite_win, axis=0)
        valid = np.isfinite(cur) & (cnt >= 2)
        less = np.sum(np.where(finite_win, win < cur[None, :], False), axis=0)
        eq = np.sum(np.where(finite_win, win == cur[None, :], False), axis=0)
        rank = (less + 0.5 * (eq - 1)) / np.maximum(cnt - 1, 1)
        out[t] = np.where(valid, rank, np.nan)
    return out


def ts_delta(x: np.ndarray, d: int) -> np.ndarray:
    x = _ensure_2d(x)
    prev = _shift_past(x, d)
    return x - prev


def ts_ret(x: np.ndarray, d: int) -> np.ndarray:
    x = _ensure_2d(x)
    prev = _shift_past(x, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(prev) & (np.abs(prev) > 1e-12), (x - prev) / prev, np.nan)


def ts_corr(x: np.ndarray, y: np.ndarray, w: int) -> np.ndarray:
    x = _ensure_2d(x)
    y = _ensure_2d(y)
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        start = max(0, t - w + 1)
        wx = x[start : t + 1]
        wy = y[start : t + 1]
        mask = np.isfinite(wx) & np.isfinite(wy)
        cnt = np.sum(mask, axis=0)
        mx = np.sum(np.where(mask, wx, 0.0), axis=0) / np.maximum(cnt, 1)
        my = np.sum(np.where(mask, wy, 0.0), axis=0) / np.maximum(cnt, 1)
        dx = np.where(mask, wx - mx[None, :], 0.0)
        dy = np.where(mask, wy - my[None, :], 0.0)
        cov = np.sum(dx * dy, axis=0)
        vx = np.sum(dx * dx, axis=0)
        vy = np.sum(dy * dy, axis=0)
        denom = np.sqrt(vx * vy)
        valid = (cnt >= 3) & (denom > 1e-12)
        out[t] = np.where(valid, np.clip(cov / np.maximum(denom, 1e-12), -1.0, 1.0), np.nan)
    return out


def decay_linear(x: np.ndarray, w: int) -> np.ndarray:
    x = _ensure_2d(x)
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    full_weights = np.arange(1, w + 1, dtype=np.float64)
    for t in range(T):
        start = max(0, t - w + 1)
        win = x[start : t + 1]
        k = win.shape[0]
        wts = full_weights[-k:, None]
        mask = np.isfinite(win)
        wsum = np.sum(np.where(mask, wts, 0.0), axis=0)
        vsum = np.sum(np.where(mask, win * wts, 0.0), axis=0)
        out[t] = np.where(wsum > 0, vsum / np.maximum(wsum, 1e-12), np.nan)
    return out


# ---------------- Cross-sectional operators (PIT-masked) ----------------


def cs_rank(x: np.ndarray, pit_mask: np.ndarray) -> np.ndarray:
    x = _ensure_2d(x)
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        valid = pit_mask[t] & np.isfinite(x[t])
        cnt = int(np.sum(valid))
        if cnt < 2:
            continue
        vals = x[t, valid]
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty(cnt, dtype=np.float64)
        ranks[order] = np.arange(cnt, dtype=np.float64)
        # Handle ties via average rank
        sorted_vals = vals[order]
        i = 0
        while i < cnt:
            j = i + 1
            while j < cnt and sorted_vals[j] == sorted_vals[i]:
                j += 1
            if j - i > 1:
                ranks[order[i:j]] = 0.5 * (i + j - 1)
            i = j
        # Center to [-0.5, +0.5]
        out[t, valid] = ranks / (cnt - 1) - 0.5
    return out


def cs_zscore(x: np.ndarray, pit_mask: np.ndarray) -> np.ndarray:
    x = _ensure_2d(x)
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        valid = pit_mask[t] & np.isfinite(x[t])
        cnt = int(np.sum(valid))
        if cnt < 2:
            continue
        vals = x[t, valid]
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        if sd > 1e-12:
            out[t, valid] = np.clip((vals - mu) / sd, -4.0, 4.0)
        else:
            out[t, valid] = 0.0
    return out


def cs_demean(x: np.ndarray, pit_mask: np.ndarray) -> np.ndarray:
    x = _ensure_2d(x)
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        valid = pit_mask[t] & np.isfinite(x[t])
        if int(np.sum(valid)) < 2:
            continue
        vals = x[t, valid]
        out[t, valid] = vals - np.mean(vals)
    return out


# ---------------- Elementwise operators ----------------


def abs_val(x: np.ndarray) -> np.ndarray:
    return np.abs(_ensure_2d(x))


def sign(x: np.ndarray) -> np.ndarray:
    return np.sign(_ensure_2d(x))


def log1p_abs(x: np.ndarray) -> np.ndarray:
    x = _ensure_2d(x)
    return np.sign(x) * np.log1p(np.abs(x))


def clip(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(_ensure_2d(x), float(lo), float(hi))


def safe_div(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = _ensure_2d(x)
    y = _ensure_2d(y)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(x) & np.isfinite(y) & (np.abs(y) > 1e-12), x / y, 0.0)


def neg(x: np.ndarray) -> np.ndarray:
    return -_ensure_2d(x)


def add(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return _ensure_2d(x) + _ensure_2d(y)


def sub(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return _ensure_2d(x) - _ensure_2d(y)


def mul(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return _ensure_2d(x) * _ensure_2d(y)


@dataclass(frozen=True)
class OperatorSpec:
    name: str
    fn: Callable[..., np.ndarray]
    arity: tuple[int, ...]
    needs_pit_mask: bool = False
    window_arg_indices: tuple[int, ...] = ()
    lag_arg_indices: tuple[int, ...] = ()
    scalar_arg_indices: tuple[int, ...] = ()


OPERATOR_REGISTRY: dict[str, OperatorSpec] = {
    "ts_mean": OperatorSpec("ts_mean", ts_mean, (2,), window_arg_indices=(1,)),
    "ts_sum": OperatorSpec("ts_sum", ts_sum, (2,), window_arg_indices=(1,)),
    "ts_std": OperatorSpec("ts_std", ts_std, (2,), window_arg_indices=(1,)),
    "ts_zscore": OperatorSpec("ts_zscore", ts_zscore, (2,), window_arg_indices=(1,)),
    "ts_rank": OperatorSpec("ts_rank", ts_rank, (2,), window_arg_indices=(1,)),
    "ts_delta": OperatorSpec("ts_delta", ts_delta, (2,), lag_arg_indices=(1,)),
    "ts_ret": OperatorSpec("ts_ret", ts_ret, (2,), lag_arg_indices=(1,)),
    "ts_corr": OperatorSpec("ts_corr", ts_corr, (3,), window_arg_indices=(2,)),
    "decay_linear": OperatorSpec("decay_linear", decay_linear, (2,), window_arg_indices=(1,)),
    "cs_rank": OperatorSpec("cs_rank", cs_rank, (1,), needs_pit_mask=True),
    "cs_zscore": OperatorSpec("cs_zscore", cs_zscore, (1,), needs_pit_mask=True),
    "cs_demean": OperatorSpec("cs_demean", cs_demean, (1,), needs_pit_mask=True),
    "abs_val": OperatorSpec("abs_val", abs_val, (1,)),
    "sign": OperatorSpec("sign", sign, (1,)),
    "log1p_abs": OperatorSpec("log1p_abs", log1p_abs, (1,)),
    "clip": OperatorSpec("clip", clip, (3,), scalar_arg_indices=(1, 2)),
    "safe_div": OperatorSpec("safe_div", safe_div, (2,)),
    "neg": OperatorSpec("neg", neg, (1,)),
    "add": OperatorSpec("add", add, (2,)),
    "sub": OperatorSpec("sub", sub, (2,)),
    "mul": OperatorSpec("mul", mul, (2,)),
}


def registry_fingerprint() -> str:
    import hashlib

    items = sorted(OPERATOR_REGISTRY.keys()) + ["|"] + sorted(ALLOWED_FIELDS)
    return hashlib.sha256(",".join(items).encode("utf-8")).hexdigest()


def call_operator(spec: OperatorSpec, args: list[Any], pit_mask: np.ndarray) -> np.ndarray:
    if spec.needs_pit_mask:
        return spec.fn(*args, pit_mask=pit_mask)
    return spec.fn(*args)
