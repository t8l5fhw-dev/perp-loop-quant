"""Canonical schema and aligned (T, N) panel representation for crypto perpetual futures."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

REQUIRED_COLUMNS: list[str] = [
    "ts",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "mark_price",
    "mark_low",
    "mark_high",
    "volume",
    "quote_volume",
    "funding_rate",
    "open_interest",
    "basis",
    "is_listed",
]

FLOAT_FIELDS: list[str] = [
    "open",
    "high",
    "low",
    "close",
    "mark_price",
    "mark_low",
    "mark_high",
    "volume",
    "quote_volume",
    "funding_rate",
    "open_interest",
    "basis",
]


def validate_perp_dataframe(df: pl.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Perp DataFrame missing required columns: {missing}")
    if df.height == 0:
        raise ValueError("Perp DataFrame is empty")


@dataclass
class PerpPanel:
    """Aligned 2D NumPy arrays (T, N) for vectorized causal research & backtesting."""

    timestamps: np.ndarray  # shape (T,), int64 epoch ms
    symbols: list[str]  # length N
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    mark_price: np.ndarray
    mark_low: np.ndarray
    mark_high: np.ndarray
    volume: np.ndarray
    quote_volume: np.ndarray
    funding_rate: np.ndarray
    open_interest: np.ndarray
    basis: np.ndarray
    is_listed: np.ndarray  # bool (T, N)

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.timestamps), len(self.symbols))

    @property
    def n_bars(self) -> int:
        return len(self.timestamps)

    @property
    def n_symbols(self) -> int:
        return len(self.symbols)

    @property
    def ret_1(self) -> np.ndarray:
        """Strictly causal bar-to-bar simple return (r[t] = close[t]/close[t-1] - 1)."""
        out = np.full_like(self.close, np.nan, dtype=np.float64)
        prev = self.close[:-1]
        curr = self.close[1:]
        with np.errstate(divide="ignore", invalid="ignore"):
            valid = np.isfinite(prev) & np.isfinite(curr) & (prev > 0)
            out[1:] = np.where(valid, curr / prev - 1.0, np.nan)
        return out

    def get_field(self, name: str) -> np.ndarray:
        if name == "ret_1":
            return self.ret_1
        if name in FLOAT_FIELDS:
            return getattr(self, name)
        raise KeyError(f"Unknown panel field: {name}")

    def symbol_index(self, symbol: str) -> int | None:
        try:
            return self.symbols.index(symbol)
        except ValueError:
            return None

    def slice_bars(self, start: int, end: int) -> PerpPanel:
        return PerpPanel(
            timestamps=self.timestamps[start:end].copy(),
            symbols=list(self.symbols),
            open=self.open[start:end].copy(),
            high=self.high[start:end].copy(),
            low=self.low[start:end].copy(),
            close=self.close[start:end].copy(),
            mark_price=self.mark_price[start:end].copy(),
            mark_low=self.mark_low[start:end].copy(),
            mark_high=self.mark_high[start:end].copy(),
            volume=self.volume[start:end].copy(),
            quote_volume=self.quote_volume[start:end].copy(),
            funding_rate=self.funding_rate[start:end].copy(),
            open_interest=self.open_interest[start:end].copy(),
            basis=self.basis[start:end].copy(),
            is_listed=self.is_listed[start:end].copy(),
        )

    def subset_symbols(self, symbols: list[str]) -> PerpPanel:
        idx = [self.symbols.index(s) for s in symbols if s in self.symbols]
        kept = [self.symbols[i] for i in idx]
        return PerpPanel(
            timestamps=self.timestamps.copy(),
            symbols=kept,
            open=self.open[:, idx].copy(),
            high=self.high[:, idx].copy(),
            low=self.low[:, idx].copy(),
            close=self.close[:, idx].copy(),
            mark_price=self.mark_price[:, idx].copy(),
            mark_low=self.mark_low[:, idx].copy(),
            mark_high=self.mark_high[:, idx].copy(),
            volume=self.volume[:, idx].copy(),
            quote_volume=self.quote_volume[:, idx].copy(),
            funding_rate=self.funding_rate[:, idx].copy(),
            open_interest=self.open_interest[:, idx].copy(),
            basis=self.basis[:, idx].copy(),
            is_listed=self.is_listed[:, idx].copy(),
        )

    @classmethod
    def from_polars(cls, df: pl.DataFrame) -> PerpPanel:
        validate_perp_dataframe(df)
        sorted_df = df.sort(["ts", "symbol"])
        unique_ts = sorted_df.get_column("ts").unique(maintain_order=True).to_numpy().astype(np.int64)
        unique_syms = sorted(sorted_df.get_column("symbol").unique().to_list())
        T, N = len(unique_ts), len(unique_syms)

        ts_to_i = {int(t): i for i, t in enumerate(unique_ts)}
        sym_to_j = {s: j for j, s in enumerate(unique_syms)}

        row_ts = sorted_df.get_column("ts").to_numpy()
        row_sym = sorted_df.get_column("symbol").to_list()
        ii = np.fromiter((ts_to_i[int(t)] for t in row_ts), dtype=np.int64, count=sorted_df.height)
        jj = np.fromiter((sym_to_j[s] for s in row_sym), dtype=np.int64, count=sorted_df.height)

        arrays: dict[str, np.ndarray] = {}
        for field in FLOAT_FIELDS:
            mat = np.full((T, N), np.nan, dtype=np.float64)
            vals = sorted_df.get_column(field).cast(pl.Float64).to_numpy()
            mat[ii, jj] = vals
            arrays[field] = mat

        listed = np.zeros((T, N), dtype=bool)
        listed_vals = sorted_df.get_column("is_listed").cast(pl.Boolean).to_numpy()
        listed[ii, jj] = listed_vals

        return cls(
            timestamps=unique_ts,
            symbols=unique_syms,
            is_listed=listed,
            **arrays,
        )

    def to_polars(self) -> pl.DataFrame:
        T, N = self.shape
        ts_rep = np.repeat(self.timestamps, N)
        sym_rep = self.symbols * T
        data: dict[str, object] = {"ts": ts_rep, "symbol": sym_rep}
        for field in FLOAT_FIELDS:
            data[field] = getattr(self, field).reshape(-1)
        data["is_listed"] = self.is_listed.reshape(-1)
        return pl.DataFrame(data)
