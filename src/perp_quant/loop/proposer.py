"""Factor proposal generators (offline heuristic evolution & OpenAI-compatible LLM) and semantic auditor."""

from __future__ import annotations

import json
import os
from typing import Protocol

import httpx
from pydantic import BaseModel

from perp_quant.dsl.operators import ALLOWED_FIELDS, OPERATOR_REGISTRY
from perp_quant.loop.experience import ExperienceMemory


class FactorProposal(BaseModel):
    name: str
    expression: str
    hypothesis: str
    economic_rationale: str
    tokens_used: int = 0


class SemanticAuditResult(BaseModel):
    aligned: bool
    reason: str
    tokens_used: int = 0


class ProposerProtocol(Protocol):
    def propose(self, iteration: int, memory: ExperienceMemory) -> FactorProposal: ...


class SemanticAuditorProtocol(Protocol):
    def audit(self, proposal: FactorProposal) -> SemanticAuditResult: ...


class HeuristicEvolutionProposer:
    """Offline domain-grounded proposer covering crypto perpetual hypotheses (including traps & real alpha)."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self._bank: list[FactorProposal] = [
            FactorProposal(
                name="naive_momentum_24h",
                expression="cs_zscore(ts_ret(close, 6))",
                hypothesis="Cross-sectional winners over 24h continue outperforming",
                economic_rationale="Classic trend-following continuation across liquid perps",
            ),
            FactorProposal(
                name="funding_carry_reversal_6",
                expression="-cs_zscore(ts_mean(funding_rate, 6))",
                hypothesis="High smoothed funding rate indicates crowded longs prone to unwind",
                economic_rationale="Earn positive carry while fading overcrowded perpetual positioning",
            ),
            FactorProposal(
                name="funding_plus_idio_rev",
                expression="add(neg(cs_zscore(ts_mean(funding_rate, 6))), mul(-0.5, cs_zscore(ts_ret(close, 3))))",
                hypothesis="Crowded funding paired with short-term overextension mean-reverts",
                economic_rationale="Combines funding carry harvesting with 12h liquidity-provision reversal",
            ),
            FactorProposal(
                name="basis_crowding_fade",
                expression="neg(cs_zscore(ts_mean(basis, 8)))",
                hypothesis="Elevated perp-spot basis signals overheating leverage",
                economic_rationale="Basis mean-reversion toward spot index across market regimes",
            ),
            FactorProposal(
                name="oi_momentum_divergence",
                expression="neg(cs_zscore(ts_corr(open_interest, ret_1, 12)))",
                hypothesis="Price rallies driven by rapid OI buildup exhaust quickly",
                economic_rationale="Fade fragile leverage-driven price expansions",
            ),
            FactorProposal(
                name="short_term_rev_3",
                expression="neg(cs_zscore(ts_ret(close, 3)))",
                hypothesis="12h extreme outperformers mean-revert due to short-term liquidation overshoot",
                economic_rationale="Liquidity provision against forced deleveraging spikes",
            ),
            FactorProposal(
                name="vol_scaled_funding_carry",
                expression="neg(cs_zscore(safe_div(ts_mean(funding_rate, 10), ts_std(ret_1, 18))))",
                hypothesis="Risk-adjusted crowded funding predicts cross-sectional reversal",
                economic_rationale="Normalizes carry imbalance by realized volatility to avoid high-beta noise",
            ),
            FactorProposal(
                name="decay_basis_rev",
                expression="neg(cs_rank(decay_linear(basis, 12)))",
                hypothesis="Recency-weighted basis rank predicts unwind pressure",
                economic_rationale="Linearly decayed premium captures fresh crowding without stale lag",
            ),
            FactorProposal(
                name="funding_zscore_shock",
                expression="neg(cs_zscore(ts_zscore(funding_rate, 24)))",
                hypothesis="Sudden funding rate spikes relative to own history reverse faster",
                economic_rationale="Regime-relative crowding shock avoids structural bias",
            ),
            FactorProposal(
                name="volume_price_exhaustion",
                expression="neg(cs_zscore(mul(ts_ret(close, 6), ts_zscore(quote_volume, 18))))",
                hypothesis="High-volume breakout exhaustion leads to cross-sectional pullback",
                economic_rationale="Volume surge at extremes marks retail climax",
            ),
            FactorProposal(
                name="basis_delta_fade",
                expression="neg(cs_rank(ts_delta(basis, 4)))",
                hypothesis="Rapidly widening basis signals impatient taker longs",
                economic_rationale="Mean reversion after aggressive perp taker flow",
            ),
            FactorProposal(
                name="oi_zscore_rev",
                expression="neg(cs_zscore(ts_zscore(open_interest, 20)))",
                hypothesis="Abnormally high open interest relative to baseline raises squeeze risk",
                economic_rationale="Positioning normalization reduces tail exposure",
            ),
            FactorProposal(
                name="long_momentum_72h",
                expression="cs_rank(ts_ret(close, 18))",
                hypothesis="3-day relative strength persists cross-sectionally",
                economic_rationale="Medium-term crypto rotation momentum",
            ),
            FactorProposal(
                name="close_mark_dislocation",
                expression="neg(cs_zscore(safe_div(sub(close, mark_price), mark_price)))",
                hypothesis="Temporary last-to-mark premium snaps back toward index",
                economic_rationale="Microstructure dislocation mean reversion",
            ),
            FactorProposal(
                name="funding_basis_combo_rank",
                expression="neg(add(cs_rank(ts_mean(funding_rate, 8)), cs_rank(ts_mean(basis, 6))))",
                hypothesis="Joint rank of funding and basis robustly flags leveraged crowding",
                economic_rationale="Rank aggregation reduces sensitivity to extreme outlier prints",
            ),
            FactorProposal(
                name="smoothed_rev_decay",
                expression="neg(cs_zscore(decay_linear(ret_1, 6)))",
                hypothesis="Smoothed recent return reversal reduces turnover vs raw lag",
                economic_rationale="Lower-turnover liquidity provision",
            ),
            FactorProposal(
                name="oi_delta_x_funding",
                expression="neg(cs_zscore(mul(ts_delta(log1p_abs(open_interest), 6), ts_mean(funding_rate, 6))))",
                hypothesis="Rising OI combined with positive funding indicates fragile long crowding",
                economic_rationale="Targets fresh leveraged positioning rather than passive carry",
            ),
            FactorProposal(
                name="funding_rank_12",
                expression="neg(cs_rank(ts_mean(funding_rate, 12)))",
                hypothesis="Slow 48h funding rank harvests persistent crowding premia",
                economic_rationale="Ultra-low turnover carry signal surviving 2x fees",
            ),
            FactorProposal(
                name="vol_adjusted_rev_6",
                expression="neg(cs_zscore(safe_div(ts_ret(close, 6), ts_std(ret_1, 24))))",
                hypothesis="Volatility-normalized 24h return reversal",
                economic_rationale="Prevents low-vol coins from being overwhelmed by noisy alts",
            ),
            FactorProposal(
                name="clip_funding_carry_4",
                expression="neg(cs_zscore(clip(ts_mean(funding_rate, 4), -0.003, 0.003)))",
                hypothesis="Winsorized short-window funding carry reversal",
                economic_rationale="Caps outlier funding spikes to stabilize weights",
            ),
        ]

    def propose(self, iteration: int, memory: ExperienceMemory) -> FactorProposal:
        idx = iteration % len(self._bank)
        return self._bank[idx]


class OpenAICompatibleProposer:
    """Calls any OpenAI-compatible chat completions endpoint to propose structured FactorProposal JSON."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float = 45.0,
    ):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
        self.timeout = timeout
        if not self.api_key:
            raise ValueError(
                "OpenAICompatibleProposer requires OPENAI_API_KEY env var or explicit api_key."
            )

    def propose(self, iteration: int, memory: ExperienceMemory) -> FactorProposal:
        ops = sorted(OPERATOR_REGISTRY.keys())
        fields = sorted(ALLOWED_FIELDS)
        summary = json.dumps(memory.compact_summary(), ensure_ascii=False)
        system_msg = (
            "You are a quantitative researcher designing strictly causal cross-sectional crypto perpetual "
            "futures alpha factors. Respond ONLY with a valid JSON object matching keys: "
            '{"name": str, "expression": str, "hypothesis": str, "economic_rationale": str}. '
            f"Allowed fields: {fields}. Allowed operators: {ops}. "
            "Rules: no Python attributes, subscripts, imports, or negative lags; window>=2, lag>=1."
        )
        user_msg = f"Iteration {iteration}. Prior experience memory:\n{summary}\nPropose one novel hypothesis."
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "temperature": 0.4,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": user_msg},
                    ],
                },
            )
            resp.raise_for_status()
            data = resp.json()

        content = data["choices"][0]["message"]["content"]
        tokens = int(data.get("usage", {}).get("total_tokens", 0))
        parsed = json.loads(content)
        return FactorProposal(
            name=str(parsed["name"]),
            expression=str(parsed["expression"]),
            hypothesis=str(parsed.get("hypothesis", "")),
            economic_rationale=str(parsed.get("economic_rationale", "")),
            tokens_used=tokens,
        )


class MockSemanticAuditor:
    """Lightweight offline semantic check verifying hypothesis is non-empty (NEVER overrides numeric gates)."""

    def audit(self, proposal: FactorProposal) -> SemanticAuditResult:
        if not proposal.hypothesis.strip() or not proposal.economic_rationale.strip():
            return SemanticAuditResult(
                aligned=False, reason="Missing economic hypothesis or rationale."
            )
        return SemanticAuditResult(aligned=True, reason="ok")
