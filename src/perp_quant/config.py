"""Pydantic configuration models, deterministic contract hashing, and static path gate."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class UniverseConfig(BaseModel):
    min_24h_quote_volume_usd: float = Field(gt=0)
    min_active_symbols: int = Field(ge=2)
    btc_symbol: str = "BTCUSDT"


class PortfolioConfig(BaseModel):
    target_annual_vol: float = Field(gt=0, le=5.0)
    max_gross_leverage: float = Field(gt=0, le=20.0)
    max_single_weight: float = Field(gt=0, le=1.0)
    rebalance_every_bars: int = Field(ge=1)
    long_short_quantile: float = Field(gt=0, le=0.5)
    vol_lookback_bars: int = Field(ge=6, default=42)
    weighting_scheme: Literal["equal", "inverse_vol"] = "equal"
    asset_vol_lookback_bars: int = Field(ge=6, default=42)
    portfolio_mode: Literal["cross_sectional", "time_series"] = "cross_sectional"
    sleeve_modes: dict[str, Literal["cross_sectional", "time_series"]] = Field(default_factory=dict)
    sleeve_weights: dict[str, float] = Field(default_factory=dict)
    sleeve_factors: dict[str, str] = Field(default_factory=dict)
    max_abs_funding_rate: float | None = Field(default=None, gt=0.0, le=0.5)
    funding_guard_lookback_bars: int = Field(default=6, ge=1, le=42)


class DSLConfig(BaseModel):
    max_ast_depth: int = Field(ge=2, le=12)
    max_ast_nodes: int = Field(ge=3, le=100)
    max_factor_corr_with_library: float = Field(gt=0, le=1.0)
    min_ast_novelty_jaccard_dist: float = Field(ge=0, le=1.0)


class GatesConfig(BaseModel):
    min_net_sharpe_discovery: float
    min_net_sharpe_validation: float
    elevated_cost_multiplier: float = Field(ge=1.0)
    bootstrap_resamples: int = Field(ge=100)
    bootstrap_ci_alpha: float = Field(gt=0, lt=0.5)
    max_abs_btc_beta: float = Field(gt=0, le=1.0)
    max_single_regime_pnl_share: float = Field(gt=0, le=1.0)
    max_liquidations: int = Field(ge=0)
    min_dsr_prob: float = Field(ge=0.0, le=1.0)
    min_bars_discovery: int = Field(ge=20)
    min_bars_validation: int = Field(ge=20)
    min_bars_holdout: int = Field(ge=20, default=120)


class LoopConfig(BaseModel):
    trial_budget: int = Field(ge=1)
    shortlist_size: int = Field(ge=1, le=10)
    max_stagnation: int = Field(ge=1)
    max_frustration: int = Field(ge=1)
    max_no_progress: int = Field(ge=1)
    max_tokens: int = Field(ge=1)
    trigram_similarity_threshold: float = Field(gt=0, le=1.0)


class WatchdogConfig(BaseModel):
    poll_interval_sec: int = Field(ge=1)
    max_daily_drawdown: float = Field(gt=0, lt=1.0)
    max_total_drawdown: float = Field(gt=0, lt=1.0)
    min_margin_ratio: float = Field(gt=0, lt=1.0)
    max_abs_funding_rate_8h: float = Field(gt=0)
    max_position_drift_pct: float = Field(gt=0, lt=1.0)


class ConstitutionConfig(BaseModel):
    bar_interval: Literal["15m", "1h", "4h", "1d"] = "4h"
    trading_days_per_year: int | None = Field(default=None, ge=100, le=366)
    universe: UniverseConfig
    portfolio: PortfolioConfig
    dsl: DSLConfig
    gates: GatesConfig
    loop: LoopConfig
    watchdog: WatchdogConfig

    @property
    def bars_per_year(self) -> int:
        if self.trading_days_per_year is not None:
            return int(round(self.trading_days_per_year * (24.0 / self.bar_hours)))
        mapping = {"15m": 365 * 96, "1h": 365 * 24, "4h": 365 * 6, "1d": 365}
        return mapping[self.bar_interval]

    @property
    def bar_hours(self) -> float:
        mapping = {"15m": 0.25, "1h": 1.0, "4h": 4.0, "1d": 24.0}
        return mapping[self.bar_interval]

    @property
    def bar_step_minutes(self) -> int:
        mapping = {"15m": 15, "1h": 60, "4h": 240, "1d": 1440}
        return mapping[self.bar_interval]

    def contract_hash(self) -> str:
        payload = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class VenueConfig(BaseModel):
    name: Literal["BINANCE"] = "BINANCE"
    funding_interval_hours: int = Field(ge=1, le=24)
    maker_fee_bps: float = Field(ge=0)
    taker_fee_bps: float = Field(ge=0)
    slippage_bps: float = Field(ge=0)
    maintenance_margin_rate: float = Field(gt=0, lt=0.5)
    price_sig_figs: int | None = None

    @property
    def round_trip_taker_cost_rate(self) -> float:
        return (self.taker_fee_bps + self.slippage_bps) / 10_000.0

    def contract_hash(self) -> str:
        payload = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class GateConfig(BaseModel):
    version: int = 1
    max_files: int = Field(ge=1, default=10)
    denylist: list[str] = Field(default_factory=list)
    auto_allowlist: list[str] = Field(default_factory=list)


class PathGateResult(BaseModel):
    allowed: bool
    reason: str
    blocked_paths: list[str] = Field(default_factory=list)


def _strip_dot_slash(path_str: str) -> str:
    norm = path_str.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Convert POSIX glob pattern to regex where wildcards match dotfiles (dot=True)."""
    norm = _strip_dot_slash(pattern)
    i = 0
    n = len(norm)
    parts: list[str] = ["^"]
    while i < n:
        ch = norm[i]
        if ch == "*":
            if i + 1 < n and norm[i + 1] == "*":
                if i + 2 < n and norm[i + 2] == "/":
                    # Zero or more directory segments including hidden ones
                    parts.append("(?:.*/)?")
                    i += 3
                else:
                    parts.append(".*")
                    i += 2
            else:
                parts.append("[^/]*")
                i += 1
        elif ch == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(ch))
            i += 1
    parts.append("$")
    return re.compile("".join(parts))


def _matches_glob(path_str: str, pattern: str) -> bool:
    norm_path = _strip_dot_slash(path_str)
    return bool(_glob_to_regex(pattern).match(norm_path))


def check_path_gate(
    paths: list[str],
    gate_cfg: GateConfig,
    require_allowlist: bool = False,
) -> PathGateResult:
    """Enforce static path denylist, max file count, and optional allowlist (dot=True)."""
    if len(paths) > gate_cfg.max_files:
        return PathGateResult(
            allowed=False,
            reason=f"File count {len(paths)} exceeds max_files={gate_cfg.max_files}",
            blocked_paths=list(paths),
        )

    denied: list[str] = []
    for p in paths:
        for pat in gate_cfg.denylist:
            if _matches_glob(p, pat):
                denied.append(p)
                break
    if denied:
        return PathGateResult(
            allowed=False,
            reason=f"Paths match static denylist: {denied}",
            blocked_paths=denied,
        )

    if require_allowlist and gate_cfg.auto_allowlist:
        outside = [
            p for p in paths if not any(_matches_glob(p, pat) for pat in gate_cfg.auto_allowlist)
        ]
        if outside:
            return PathGateResult(
                allowed=False,
                reason=f"Paths outside auto_allowlist: {outside}",
                blocked_paths=outside,
            )

    return PathGateResult(allowed=True, reason="ok")


def load_constitution(path: Path | str | None = None) -> ConstitutionConfig:
    target = Path(path) if path else PROJECT_ROOT / "config" / "constitution.yaml"
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    return ConstitutionConfig.model_validate(data)


def load_venue(venue: str = "BINANCE", path: Path | str | None = None) -> VenueConfig:
    if path:
        target = Path(path)
    else:
        name = venue.upper()
        if name in {"BINANCE", "BINANCE_FUTURES", "BINANCE_UM"}:
            target = PROJECT_ROOT / "config" / "venues" / "binance_futures.yaml"
        elif name in {"HYPERLIQUID", "HL"}:
            raise ValueError("Hyperliquid support is deferred; only BINANCE USD-M Futures is enabled.")
        else:
            raise ValueError(f"Unsupported venue: {venue}. Currently supported: BINANCE.")
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    return VenueConfig.model_validate(data)


def load_gate(path: Path | str | None = None) -> GateConfig:
    target = Path(path) if path else PROJECT_ROOT / "config" / "gate.yaml"
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    return GateConfig.model_validate(data)


def combined_contract_hash(
    constitution: ConstitutionConfig,
    venue: VenueConfig,
    extra: dict[str, str] | None = None,
) -> str:
    payload = {
        "constitution": constitution.contract_hash(),
        "venue": venue.contract_hash(),
        **(extra or {}),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
