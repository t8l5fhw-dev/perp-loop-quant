"""Structured Experience Memory with pruning (prevents state rot & unbounded rule bloat)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class PriorEntry(BaseModel):
    name: str
    expression: str
    ast_hash: str
    hypothesis: str
    sharpe: float
    dsr_prob: float
    recorded_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class RefutedEntry(BaseModel):
    name: str
    expression: str
    ast_hash: str
    failed_gates: list[str]
    recorded_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class LibraryEntry(BaseModel):
    name: str
    expression: str
    ast_hash: str
    discovery_sharpe: float
    admitted_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class ExperienceMemory(BaseModel):
    """Distilled research knowledge separating promising priors from refuted dead ends."""

    promising_priors: list[PriorEntry] = Field(default_factory=list)
    refuted_constraints: list[RefutedEntry] = Field(default_factory=list)
    factor_library: list[LibraryEntry] = Field(default_factory=list)
    last_pruned_at: str | None = None

    def record_prior(
        self, name: str, expression: str, ast_hash: str, hypothesis: str, sharpe: float, dsr_prob: float
    ) -> None:
        if any(p.ast_hash == ast_hash for p in self.promising_priors):
            return
        self.promising_priors.append(
            PriorEntry(
                name=name,
                expression=expression,
                ast_hash=ast_hash,
                hypothesis=hypothesis,
                sharpe=sharpe,
                dsr_prob=dsr_prob,
            )
        )

    def record_refuted(
        self, name: str, expression: str, ast_hash: str, failed_gates: list[str]
    ) -> None:
        if any(r.ast_hash == ast_hash for r in self.refuted_constraints):
            return
        self.refuted_constraints.append(
            RefutedEntry(
                name=name,
                expression=expression,
                ast_hash=ast_hash,
                failed_gates=failed_gates,
            )
        )

    def admit_to_library(self, name: str, expression: str, ast_hash: str, discovery_sharpe: float) -> None:
        if any(e.ast_hash == ast_hash for e in self.factor_library):
            return
        self.factor_library.append(
            LibraryEntry(
                name=name,
                expression=expression,
                ast_hash=ast_hash,
                discovery_sharpe=discovery_sharpe,
            )
        )

    def seen_hashes(self) -> set[str]:
        s = {p.ast_hash for p in self.promising_priors}
        s |= {r.ast_hash for r in self.refuted_constraints}
        s |= {l.ast_hash for l in self.factor_library}
        return s

    def prune(self, max_priors: int = 50, max_refuted: int = 100) -> None:
        """Keep top priors by Sharpe and most recent refuted entries to prevent state rot."""
        if len(self.promising_priors) > max_priors:
            self.promising_priors = sorted(
                self.promising_priors, key=lambda x: x.sharpe, reverse=True
            )[:max_priors]
        if len(self.refuted_constraints) > max_refuted:
            self.refuted_constraints = self.refuted_constraints[-max_refuted:]
        self.last_pruned_at = datetime.now(UTC).isoformat()

    def compact_summary(self) -> dict[str, Any]:
        return {
            "promising_priors": [
                {"name": p.name, "expression": p.expression, "sharpe": round(p.sharpe, 3)}
                for p in self.promising_priors[-8:]
            ],
            "refuted_constraints": [
                {"name": r.name, "expression": r.expression, "failed": r.failed_gates[:3]}
                for r in self.refuted_constraints[-10:]
            ],
            "library_size": len(self.factor_library),
        }

    def save(self, path: Path | str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> ExperienceMemory:
        target = Path(path)
        if not target.exists():
            return cls()
        return cls.model_validate_json(target.read_text(encoding="utf-8"))
