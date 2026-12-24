"""Live performance decay & slippage drift monitor closing the loop back to the R&D engine."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from perp_quant.backtest.metrics import compute_annualized_sharpe


class ResearchCampaignTicket(BaseModel):
    ticket_id: str
    reason: str
    retired_expression: str
    retired_name: str
    live_sharpe: float
    certified_sharpe: float
    slippage_ratio: float
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    status: Literal["open", "completed"] = "open"


class DriftReport(BaseModel):
    strategy_name: str
    expression: str
    live_bars: int
    live_sharpe: float
    certified_sharpe: float
    live_mean_zscore: float
    modeled_slippage_bps: float
    realized_slippage_bps: float
    slippage_ratio: float
    action: Literal["KEEP", "DEWEIGHT", "RETIRE"]
    reason: str
    ticket: ResearchCampaignTicket | None = None


class DriftMonitor:
    """Detects live alpha decay or execution slippage blowouts and emits R&D campaign tickets."""

    def __init__(
        self,
        bars_per_year: int = 365 * 6,
        min_bars: int = 30,
        retire_zscore: float = -2.0,
        deweight_zscore: float = -1.0,
        max_slippage_ratio: float = 2.0,
        tickets_dir: Path | str | None = None,
    ):
        self.bars_per_year = bars_per_year
        self.min_bars = min_bars
        self.retire_zscore = retire_zscore
        self.deweight_zscore = deweight_zscore
        self.max_slippage_ratio = max_slippage_ratio
        self.tickets_dir = Path(tickets_dir) if tickets_dir else None

    def evaluate(
        self,
        live_returns: np.ndarray,
        realized_slippage_bps: float,
        modeled_slippage_bps: float,
        strategy_name: str,
        expression: str,
        certified_sharpe: float,
    ) -> DriftReport:
        r = np.asarray(live_returns, dtype=np.float64)
        r = r[np.isfinite(r)]
        n = len(r)
        live_sr = compute_annualized_sharpe(r, self.bars_per_year)
        slip_ratio = realized_slippage_bps / max(modeled_slippage_bps, 1e-6)

        if n < self.min_bars:
            return DriftReport(
                strategy_name=strategy_name,
                expression=expression,
                live_bars=n,
                live_sharpe=live_sr,
                certified_sharpe=certified_sharpe,
                live_mean_zscore=0.0,
                modeled_slippage_bps=modeled_slippage_bps,
                realized_slippage_bps=realized_slippage_bps,
                slippage_ratio=slip_ratio,
                action="KEEP",
                reason=f"Insufficient live bars ({n} < {self.min_bars})",
            )

        # Standardized z-score of realized mean return against certified Sharpe baseline
        sd = float(np.std(r, ddof=1))
        expected_bar_mean = (certified_sharpe / np.sqrt(self.bars_per_year)) * max(sd, 1e-9)
        se = max(sd / np.sqrt(n), 1e-12)
        zscore = float((np.mean(r) - expected_bar_mean) / se)

        action: Literal["KEEP", "DEWEIGHT", "RETIRE"] = "KEEP"
        reasons: list[str] = []

        if slip_ratio > self.max_slippage_ratio:
            action = "RETIRE"
            reasons.append(f"Realized slippage ratio {slip_ratio:.2f}x > {self.max_slippage_ratio:.2f}x")
        if zscore <= self.retire_zscore:
            action = "RETIRE"
            reasons.append(f"Live mean z-score {zscore:.2f} <= {self.retire_zscore:.2f}")
        elif zscore <= self.deweight_zscore and action == "KEEP":
            action = "DEWEIGHT"
            reasons.append(f"Live mean z-score {zscore:.2f} <= {self.deweight_zscore:.2f}")

        ticket: ResearchCampaignTicket | None = None
        if action == "RETIRE":
            ts_tag = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            ticket = ResearchCampaignTicket(
                ticket_id=f"retire_{strategy_name}_{ts_tag}",
                reason="; ".join(reasons),
                retired_expression=expression,
                retired_name=strategy_name,
                live_sharpe=live_sr,
                certified_sharpe=certified_sharpe,
                slippage_ratio=slip_ratio,
            )
            if self.tickets_dir is not None:
                self.tickets_dir.mkdir(parents=True, exist_ok=True)
                tpath = self.tickets_dir / f"{ticket.ticket_id}.json"
                tpath.write_text(ticket.model_dump_json(indent=2), encoding="utf-8")

        return DriftReport(
            strategy_name=strategy_name,
            expression=expression,
            live_bars=n,
            live_sharpe=live_sr,
            certified_sharpe=certified_sharpe,
            live_mean_zscore=zscore,
            modeled_slippage_bps=modeled_slippage_bps,
            realized_slippage_bps=realized_slippage_bps,
            slippage_ratio=slip_ratio,
            action=action,
            reason="; ".join(reasons) if reasons else "Within certified distribution",
            ticket=ticket,
        )
