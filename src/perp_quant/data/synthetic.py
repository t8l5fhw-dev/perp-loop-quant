"""Realistic synthetic crypto perpetual futures dataset generator with planted cross-sectional alpha."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from perp_quant.data.splits import StageStore

DEFAULT_SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "AVAXUSDT",
    "ARBUSDT",
    "OPUSDT",
    "LINKUSDT",
    "DOGEUSDT",
    "SUIUSDT",
    "AAVEUSDT",
    "DEADUSDT",  # Simulates illiquid / delisted symbol for PIT filtering tests
]


def _rolling_mean_1d(arr: np.ndarray, window: int) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float64)
    csum = np.cumsum(np.insert(arr, 0, 0.0))
    for t in range(len(arr)):
        start = max(0, t - window + 1)
        out[t] = (csum[t + 1] - csum[start]) / (t - start + 1)
    return out


def generate_synthetic_perp_dataset(
    output_dir: Path | str,
    venue: str = "BINANCE",
    n_symbols: int = 12,
    n_bars: int = 1800,
    bar_hours: int = 4,
    seed: int = 42,
) -> StageStore:
    """Generate synthetic perpetual futures data across bear, chop, and bull regimes.

    Plants a realistic, low-turnover cross-sectional alpha driven by:
      1) funding-rate crowding reversal (high smoothed funding predicts negative idio return)
      2) short-term idiosyncratic return reversal
    While injecting strong heterogeneous BTC beta (0.8-1.8) and an illiquid/delisted symbol.
    """
    rng = np.random.default_rng(seed)
    symbols = DEFAULT_SYMBOLS[:n_symbols]
    if len(symbols) < n_symbols:
        for i in range(len(symbols), n_symbols):
            symbols.append(f"ALT{i}USDT")
    N = len(symbols)
    T = n_bars

    venue_upper = venue.upper()
    funding_interval_hours = 1 if "HYPERLIQUID" in venue_upper else 8
    funding_period_bars = max(1, funding_interval_hours // bar_hours)

    # Start timestamp: 2024-01-01T00:00:00Z in epoch ms
    start_ms = 1_704_067_200_000
    step_ms = bar_hours * 3600 * 1000
    timestamps = start_ms + np.arange(T, dtype=np.int64) * step_ms

    # Piecewise regimes repeated across discovery, validation, and holdout so EVERY split
    # contains bear, chop, and bull BTC regimes for realistic regime-stability gating.
    def regime_drift_and_vol(t: int) -> tuple[float, float]:
        # 180-bar (~30d at 4h) cycles: bear -> chop -> bull
        phase = (t // 60) % 3
        if phase == 0:
            return (-0.0014, 0.015)  # bear
        if phase == 1:
            return (0.0000, 0.010)  # chop
        return (0.0015, 0.014)  # bull

    btc_ret = np.zeros(T, dtype=np.float64)
    for t in range(T):
        mu, sigma = regime_drift_and_vol(t)
        btc_ret[t] = mu + sigma * rng.standard_normal()

    # Heterogeneous betas & base prices
    betas = np.ones(N, dtype=np.float64)
    base_prices = np.full(N, 50.0, dtype=np.float64)
    base_prices[0] = 42_000.0
    if N > 1:
        base_prices[1] = 2_400.0
    if N > 2:
        base_prices[2] = 100.0
    if N > 3:
        base_prices[3] = 320.0
    for j in range(1, N):
        betas[j] = float(rng.uniform(0.85, 1.55))
        if j >= 4:
            base_prices[j] = float(np.exp(rng.uniform(np.log(0.5), np.log(150.0))))

    # Latent persistent crowding state per symbol (AR(1)) that drives funding_rate, basis, and future reversal
    crowding = np.zeros((T, N), dtype=np.float64)
    phi = 0.88
    for t in range(1, T):
        crowding[t] = phi * crowding[t - 1] + np.sqrt(1.0 - phi**2) * rng.standard_normal(N)
    # Cross-sectionally demean crowding to keep signal clean
    crowding -= crowding.mean(axis=1, keepdims=True)

    # Generate funding rates & basis (with slight noise around latent crowding)
    raw_funding = 0.0001 + 0.00045 * crowding + 0.00008 * rng.standard_normal((T, N))
    raw_funding = np.clip(raw_funding, -0.0025, 0.0035)

    # Only settle funding on exchange boundaries (for 4h bars and 8h Binance funding, every 2nd bar)
    funding_rate = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        if (t * bar_hours) % funding_interval_hours == 0:
            funding_rate[t] = raw_funding[t]

    basis = 0.0003 + 0.0022 * crowding + 0.0005 * rng.standard_normal((T, N))

    # Build idiosyncratic returns with genuine planted alpha:
    # Future return negatively loads on lagged smoothed crowding and lagged short-term idio return
    idio_ret = np.zeros((T, N), dtype=np.float64)
    for t in range(1, T):
        w_start = max(0, t - 6)
        smoothed_crowd = crowding[w_start:t].mean(axis=0)
        smoothed_crowd = smoothed_crowd - smoothed_crowd.mean()
        prev_idio_3 = idio_ret[max(0, t - 3) : t].mean(axis=0)
        prev_idio_3 = prev_idio_3 - prev_idio_3.mean()
        # Planted cross-sectional signal + realistic idiosyncratic noise
        signal = -0.0038 * smoothed_crowd - 0.14 * prev_idio_3
        noise = 0.0095 * rng.standard_normal(N)
        idio_ret[t] = signal + noise
    # Keep BTC strictly equal to btc_ret
    idio_ret[:, 0] = 0.0

    # Combine BTC beta + idiosyncratic returns
    total_ret = btc_ret[:, None] * betas[None, :] + idio_ret
    total_ret = np.clip(total_ret, -0.25, 0.25)

    close = np.zeros((T, N), dtype=np.float64)
    close[0] = base_prices
    for t in range(1, T):
        close[t] = close[t - 1] * (1.0 + total_ret[t])

    open_ = np.vstack([base_prices[None, :], close[:-1]])
    range_pct = np.abs(rng.normal(0.008, 0.004, size=(T, N)))
    high = np.maximum(open_, close) * (1.0 + range_pct)
    low = np.minimum(open_, close) * (1.0 - range_pct)

    # Mark price tracks close closely with occasional small wick deviations
    mark_noise = rng.normal(0.0, 0.0005, size=(T, N))
    mark_price = close * (1.0 + mark_noise)
    mark_high = high * (1.0 + np.abs(rng.normal(0.0, 0.0005, size=(T, N))))
    mark_low = low * (1.0 - np.abs(rng.normal(0.0, 0.0005, size=(T, N))))

    # Quote volume (USD per bar): liquid for tradable symbols, delisted/illiquid for last symbol if "DEADUSDT"
    quote_volume = np.zeros((T, N), dtype=np.float64)
    is_listed = np.ones((T, N), dtype=bool)
    for j, sym in enumerate(symbols):
        base_qv = 120_000_000.0 if j == 0 else float(rng.uniform(8_000_000.0, 45_000_000.0))
        quote_volume[:, j] = base_qv * np.exp(0.35 * rng.standard_normal(T))
        if sym == "DEADUSDT":
            # Illiquid and delisted halfway through
            cutoff = int(T * 0.55)
            quote_volume[:, j] = 200_000.0
            is_listed[cutoff:, j] = False

    volume = np.where(close > 0, quote_volume / close, 0.0)

    # Open interest responds positively to crowding & volatility
    open_interest = np.zeros((T, N), dtype=np.float64)
    for j in range(N):
        base_oi = 400_000_000.0 if j == 0 else float(rng.uniform(25_000_000.0, 150_000_000.0))
        open_interest[:, j] = base_oi * np.exp(0.18 * crowding[:, j] + 0.05 * _rolling_mean_1d(rng.standard_normal(T), 12))

    # Build Polars DataFrame
    ts_rep = np.repeat(timestamps, N)
    sym_rep = symbols * T
    df = pl.DataFrame(
        {
            "ts": ts_rep,
            "symbol": sym_rep,
            "open": open_.reshape(-1),
            "high": high.reshape(-1),
            "low": low.reshape(-1),
            "close": close.reshape(-1),
            "mark_price": mark_price.reshape(-1),
            "mark_low": mark_low.reshape(-1),
            "mark_high": mark_high.reshape(-1),
            "volume": volume.reshape(-1),
            "quote_volume": quote_volume.reshape(-1),
            "funding_rate": funding_rate.reshape(-1),
            "open_interest": open_interest.reshape(-1),
            "basis": basis.reshape(-1),
            "is_listed": is_listed.reshape(-1),
        }
    )

    return StageStore.materialize(
        df=df,
        output_dir=output_dir,
        venue=venue_upper,
        bar_interval=f"{bar_hours}h",
    )
