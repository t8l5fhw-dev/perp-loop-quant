"""Deterministic loop circuit breaker distinguishing operational errors from scientific refutations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class AttemptRecord:
    iteration: int
    action: str
    outcome: Literal["success", "refuted", "error", "noop"]
    error: str | None = None
    tokens_used: int = 0


@dataclass(frozen=True)
class BreakerDecision:
    tripped: bool
    trigger: Literal["none", "stagnation", "frustration", "no_progress", "token_budget", "max_iterations"]
    reason: str


def normalize_error_signature(err: str | None) -> str:
    """Strip volatile tokens (timestamps, hex addrs, paths, line numbers, digits) from error text."""
    if not err:
        return ""
    s = err.strip()
    s = re.sub(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?", "<ts>", s)
    s = re.sub(r"0x[0-9a-fA-F]+", "<addr>", s)
    s = re.sub(r"(?:/[A-Za-z0-9._-]+)+/([A-Za-z0-9._-]+)", r"\1", s)
    s = re.sub(r":\d+(?::\d+)?", "", s)
    s = re.sub(r"\d+", "#", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def _char_trigrams(text: str) -> set[str]:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    if not norm:
        return set()
    if len(norm) < 3:
        return {norm}
    return {norm[i : i + 3] for i in range(len(norm) - 2)}


def trigram_jaccard(a: str, b: str) -> float:
    ta = _char_trigrams(a)
    tb = _char_trigrams(b)
    if not ta and not tb:
        return 1.0
    union = len(ta | tb)
    return len(ta & tb) / union if union > 0 else 0.0


class CircuitBreaker:
    """Pure deterministic stopper preventing infinite loops and runaway token burn.

    Crucially separates:
      - outcome="error": operational/syntax/AST/API failures that SHOULD trip stagnation / no_progress
      - outcome="refuted": valid scientific trials honestly rejected by statistical gates (normal in finance!)
        Refuted trials do NOT trip stagnation/no_progress, but repeated near-identical actions STILL trip frustration.
    """

    def __init__(
        self,
        max_stagnation: int = 3,
        max_frustration: int = 3,
        max_no_progress: int = 5,
        max_tokens: int = 500_000,
        max_iterations: int = 50,
        similarity_threshold: float = 0.85,
    ):
        self.max_stagnation = max_stagnation
        self.max_frustration = max_frustration
        self.max_no_progress = max_no_progress
        self.max_tokens = max_tokens
        self.max_iterations = max_iterations
        self.similarity_threshold = similarity_threshold

    def check(self, attempts: list[AttemptRecord], cumulative_tokens: int | None = None) -> BreakerDecision:
        if not attempts:
            return BreakerDecision(tripped=False, trigger="none", reason="ok")

        tokens = (
            cumulative_tokens
            if cumulative_tokens is not None
            else sum(a.tokens_used for a in attempts)
        )

        # Trailing consecutive operational errors (resets on valid scientific progress: success or refuted)
        trailing_errors: list[AttemptRecord] = []
        for rec in reversed(attempts):
            if rec.outcome == "error":
                trailing_errors.append(rec)
            elif rec.outcome in ("success", "refuted"):
                break
        trailing_errors.reverse()

        # Trailing non-success attempts for semantic frustration detection (catches stuck loops repeating tweaks)
        trailing_non_success: list[AttemptRecord] = []
        for rec in reversed(attempts):
            if rec.outcome in ("error", "refuted"):
                trailing_non_success.append(rec)
            elif rec.outcome == "success":
                break
        trailing_non_success.reverse()

        # 1. Stagnation: same normalized operational error signature repeated >= max_stagnation in a row
        if len(trailing_errors) >= self.max_stagnation:
            sigs = [normalize_error_signature(r.error) for r in trailing_errors[-self.max_stagnation :]]
            if sigs[0] and all(s == sigs[0] for s in sigs):
                return BreakerDecision(
                    tripped=True,
                    trigger="stagnation",
                    reason=f"Same error signature repeated {self.max_stagnation}x: '{sigs[0][:120]}'",
                )

        # 2. Frustration: near-identical action repeated >= max_frustration in a row (errors OR refuted tweaks)
        if len(trailing_non_success) >= self.max_frustration:
            window = trailing_non_success[-self.max_frustration :]
            ref = window[0].action
            if all(trigram_jaccard(ref, r.action) >= self.similarity_threshold for r in window[1:]):
                return BreakerDecision(
                    tripped=True,
                    trigger="frustration",
                    reason=f"Near-identical failed action repeated {self.max_frustration}x: '{ref[:120]}'",
                )

        # 3. No progress: >= max_no_progress consecutive operational errors
        if len(trailing_errors) >= self.max_no_progress:
            return BreakerDecision(
                tripped=True,
                trigger="no_progress",
                reason=f"{len(trailing_errors)} consecutive operational errors without a valid trial",
            )

        # 4. Token budget
        if tokens >= self.max_tokens:
            return BreakerDecision(
                tripped=True,
                trigger="token_budget",
                reason=f"Cumulative tokens {tokens} >= cap {self.max_tokens}",
            )

        # 5. Absolute iteration cap
        if len(attempts) >= self.max_iterations:
            return BreakerDecision(
                tripped=True,
                trigger="max_iterations",
                reason=f"Iterations {len(attempts)} >= max_iterations {self.max_iterations}",
            )

        return BreakerDecision(tripped=False, trigger="none", reason="ok")
