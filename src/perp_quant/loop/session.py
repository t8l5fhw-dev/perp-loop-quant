"""Keyless step-wise campaign session allowing a coding agent to act as the bounded-loop researcher."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from perp_quant.backtest.engine import build_pit_tradable_mask, run_cross_sectional_backtest
from perp_quant.backtest.gates import GateVerdict, evaluate_gates
from perp_quant.backtest.metrics import compute_cscv_pbo
from perp_quant.config import ConstitutionConfig, VenueConfig, combined_contract_hash
from perp_quant.data.splits import StageStore
from perp_quant.dsl.operators import registry_fingerprint
from perp_quant.dsl.validator import (
    FactorASTValidator,
    FactorValidationError,
    ast_similarity,
    compile_and_eval,
)
from perp_quant.loop.circuit_breaker import AttemptRecord, CircuitBreaker
from perp_quant.loop.experience import ExperienceMemory
from perp_quant.loop.ledger import TrialLedger
from perp_quant.loop.proposer import FactorProposal, MockSemanticAuditor
from perp_quant.loop.runner import CampaignSummary, CandidateRecord


def _load_stage_asset_classes(
    stage_store: StageStore,
    constitution: ConstitutionConfig,
) -> dict[str, str] | None:
    if not constitution.portfolio.sleeve_weights:
        return None
    ac_path = stage_store.root_dir / "asset_classes.json"
    if not ac_path.exists():
        return None
    return json.loads(ac_path.read_text(encoding="utf-8"))


class DiscoveryDiagnostics(BaseModel):
    campaign_id: str
    contract_hash: str
    manifest_hash: str
    n_bars: int
    n_symbols: int
    start_iso: str
    end_iso: str
    mean_active_symbols: float
    btc_total_return: float
    btc_annualized_vol: float
    median_funding_rate_nonzero: float
    trial_budget: int
    bar_interval: str


class PersistedAttempt(BaseModel):
    iteration: int
    action: str
    outcome: Literal["success", "refuted", "error", "noop"]
    error: str | None = None
    tokens_used: int = 0


class SessionState(BaseModel):
    campaign_id: str
    contract_hash: str
    status: Literal["discovery_open", "finalized", "breaker_tripped"] = "discovery_open"
    scientific_trials: int = 0
    refusals: int = 0
    iter_idx: int = 0
    attempts: list[PersistedAttempt] = Field(default_factory=list)
    seen_hashes: list[str] = Field(default_factory=list)
    seen_expressions: list[str] = Field(default_factory=list)
    passers: list[CandidateRecord] = Field(default_factory=list)
    admitted_trial_keys: dict[str, str] = Field(default_factory=dict)  # name -> npz key
    trial_return_keys: list[str] = Field(default_factory=list)
    breaker_reason: str | None = None


class StepTrialResult(BaseModel):
    status: Literal["accepted_pass", "accepted_refuted", "refused", "breaker_tripped"]
    trial_num: int | None = None
    name: str
    expression: str
    canonical_form: str | None = None
    reason: str | None = None
    verdict: GateVerdict | None = None
    remaining_budget: int
    breaker_reason: str | None = None


class AgentCampaignSession:
    """Persistent step-wise bounded R&D session for keyless agent-led research.

    Enforces the exact same contract freeze, AST validation, canonical deduplication,
    hash-chained TrialLedger, CircuitBreaker, ExperienceMemory, absolute gates, and
    Discovery/Validation/One-Use Holdout isolation as BoundedResearchLoop.
    """

    def __init__(
        self,
        stage_store: StageStore,
        campaign_dir: Path | str,
        constitution: ConstitutionConfig,
        venue_cfg: VenueConfig,
        campaign_id: str | None = None,
    ):
        self.stage_store = stage_store
        self.campaign_dir = Path(campaign_dir)
        self.campaign_dir.mkdir(parents=True, exist_ok=True)
        self.constitution = constitution
        self.venue_cfg = venue_cfg
        self.campaign_id = campaign_id or f"agent_{venue_cfg.name.lower()}"

        self.ledger = TrialLedger(self.campaign_dir / "ledger.jsonl")
        self.contract_path = self.campaign_dir / "campaign_contract.json"
        self.state_path = self.campaign_dir / "session_state.json"
        self.experience_path = self.campaign_dir / "experience.json"
        self.returns_path = self.campaign_dir / "trial_returns.npz"

        self.memory = ExperienceMemory.load(self.experience_path)
        self.auditor = MockSemanticAuditor()
        self.validator = FactorASTValidator(
            max_ast_depth=constitution.dsl.max_ast_depth,
            max_ast_nodes=constitution.dsl.max_ast_nodes,
        )
        self.breaker = CircuitBreaker(
            max_stagnation=constitution.loop.max_stagnation,
            max_frustration=constitution.loop.max_frustration,
            max_no_progress=constitution.loop.max_no_progress,
            max_tokens=constitution.loop.max_tokens,
            max_iterations=constitution.loop.trial_budget * 2,
            similarity_threshold=constitution.loop.trigram_similarity_threshold,
        )

    def _load_state(self) -> SessionState:
        if not self.state_path.exists():
            raise RuntimeError(f"Campaign not initialized: {self.state_path} missing. Run init_campaign first.")
        return SessionState.model_validate_json(self.state_path.read_text(encoding="utf-8"))

    def _save_state(self, state: SessionState) -> None:
        self.state_path.write_text(state.model_dump_json(indent=2), encoding="utf-8")

    def _load_returns_map(self) -> dict[str, np.ndarray]:
        if not self.returns_path.exists():
            return {}
        with np.load(self.returns_path) as data:
            return {k: data[k].copy() for k in data.files}

    def _save_returns_map(self, mapping: dict[str, np.ndarray]) -> None:
        np.savez_compressed(self.returns_path, **mapping)

    def init_campaign(self) -> DiscoveryDiagnostics:
        """Freeze contract, verify integrity, and emit Discovery-only diagnostics."""
        if self.state_path.exists():
            raise RuntimeError(f"Campaign already initialized at {self.campaign_dir}")

        manifest = self.stage_store.verify_integrity()
        c_hash = combined_contract_hash(
            self.constitution,
            self.venue_cfg,
            extra={
                "manifest_hash": manifest.manifest_hash,
                "operator_registry": registry_fingerprint(),
                "campaign_id": self.campaign_id,
                "mode": "agent_session",
            },
        )
        contract_payload = {
            "campaign_id": self.campaign_id,
            "contract_hash": c_hash,
            "manifest_hash": manifest.manifest_hash,
            "operator_registry_hash": registry_fingerprint(),
            "constitution": self.constitution.model_dump(),
            "venue": self.venue_cfg.model_dump(),
            "mode": "agent_session",
            "frozen_at": datetime.now(UTC).isoformat(),
        }
        self.contract_path.write_text(json.dumps(contract_payload, indent=2, sort_keys=True), encoding="utf-8")
        if self.ledger.count_event("CONTRACT_FROZEN") == 0:
            self.ledger.append(
                "CONTRACT_FROZEN",
                {"contract_hash": c_hash, "manifest_hash": manifest.manifest_hash, "mode": "agent_session"},
            )

        # Strictly load ONLY discovery stage for diagnostics
        disc = self.stage_store.load_stage("discovery")
        pit = build_pit_tradable_mask(disc, self.constitution)
        mean_active = float(np.mean(np.sum(pit, axis=1)))
        btc_idx = disc.symbol_index(self.constitution.universe.btc_symbol)
        if btc_idx is not None:
            btc_r = np.where(np.isfinite(disc.ret_1[:, btc_idx]), disc.ret_1[:, btc_idx], 0.0)
            btc_eq = np.cumprod(1.0 + btc_r)
            btc_total_ret = float(btc_eq[-1] - 1.0)
            btc_vol = float(np.std(btc_r[1:], ddof=1) * np.sqrt(self.constitution.bars_per_year))
        else:
            btc_total_ret = 0.0
            btc_vol = 0.0

        fr = disc.funding_rate[pit]
        fr_nz = fr[np.isfinite(fr) & (fr != 0.0)]
        med_fr = float(np.median(fr_nz)) if len(fr_nz) > 0 else 0.0

        state = SessionState(campaign_id=self.campaign_id, contract_hash=c_hash)
        self._save_state(state)
        self.memory.save(self.experience_path)

        return DiscoveryDiagnostics(
            campaign_id=self.campaign_id,
            contract_hash=c_hash,
            manifest_hash=manifest.manifest_hash,
            n_bars=disc.n_bars,
            n_symbols=disc.n_symbols,
            start_iso=datetime.fromtimestamp(int(disc.timestamps[0]) / 1000.0, tz=UTC).isoformat(),
            end_iso=datetime.fromtimestamp(int(disc.timestamps[-1]) / 1000.0, tz=UTC).isoformat(),
            mean_active_symbols=mean_active,
            btc_total_return=btc_total_ret,
            btc_annualized_vol=btc_vol,
            median_funding_rate_nonzero=med_fr,
            trial_budget=self.constitution.loop.trial_budget,
            bar_interval=self.constitution.bar_interval,
        )

    def step_trial(
        self,
        name: str,
        expression: str,
        hypothesis: str,
        economic_rationale: str,
    ) -> StepTrialResult:
        """Validate and evaluate a single agent-proposed factor strictly on Discovery."""
        self.ledger.verify_chain()
        state = self._load_state()
        budget = self.constitution.loop.trial_budget
        remaining = max(0, budget - state.scientific_trials)

        if state.status != "discovery_open":
            raise RuntimeError(f"Discovery is closed (status='{state.status}'). Cannot accept more trials.")
        if state.scientific_trials >= budget:
            raise RuntimeError(f"Trial budget exhausted ({state.scientific_trials}/{budget}). Call finalize_discovery().")

        attempt_objs = [
            AttemptRecord(a.iteration, a.action, a.outcome, a.error, a.tokens_used)
            for a in state.attempts
        ]
        decision = self.breaker.check(attempt_objs, cumulative_tokens=0)
        if decision.tripped:
            state.status = "breaker_tripped"
            state.breaker_reason = f"{decision.trigger}: {decision.reason}"
            self.ledger.append("BREAKER_TRIPPED", {"trigger": decision.trigger, "reason": decision.reason})
            self._save_state(state)
            return StepTrialResult(
                status="breaker_tripped",
                name=name,
                expression=expression,
                remaining_budget=remaining,
                breaker_reason=state.breaker_reason,
            )

        proposal = FactorProposal(
            name=name.strip(),
            expression=expression.strip(),
            hypothesis=hypothesis.strip(),
            economic_rationale=economic_rationale.strip(),
        )
        state.iter_idx += 1

        def refuse(reason: str) -> StepTrialResult:
            state.refusals += 1
            state.attempts.append(
                PersistedAttempt(iteration=state.iter_idx, action=proposal.expression, outcome="error", error=reason)
            )
            self.ledger.append(
                "REFUSAL", {"name": proposal.name, "expr": proposal.expression, "reason": reason}
            )
            self._save_state(state)
            return StepTrialResult(
                status="refused",
                name=proposal.name,
                expression=proposal.expression,
                reason=reason,
                remaining_budget=max(0, budget - state.scientific_trials),
            )

        audit = self.auditor.audit(proposal)
        if not audit.aligned:
            return refuse(audit.reason)

        try:
            vf = self.validator.validate(proposal.expression)
        except FactorValidationError as exc:
            return refuse(str(exc))

        seen_set = set(state.seen_hashes) | self.memory.seen_hashes()
        if vf.ast_hash in seen_set:
            return refuse(f"Duplicate canonical AST: {vf.canonical_form}")

        prev_validated = [self.validator.validate(e) for e in state.seen_expressions]
        max_sim = 0.0
        for prev_vf in prev_validated:
            sim = ast_similarity(vf, prev_vf)
            if sim > max_sim:
                max_sim = sim
        novelty_dist = 1.0 - max_sim
        if prev_validated and novelty_dist < self.constitution.dsl.min_ast_novelty_jaccard_dist:
            return refuse(
                f"Near-duplicate AST novelty={novelty_dist:.3f} < {self.constitution.dsl.min_ast_novelty_jaccard_dist:.3f}"
            )

        state.seen_hashes.append(vf.ast_hash)
        state.seen_expressions.append(vf.expression)

        # Evaluate strictly on DISCOVERY
        disc_panel = self.stage_store.load_stage("discovery")
        disc_pit = build_pit_tradable_mask(disc_panel, self.constitution)
        scores = compile_and_eval(
            vf.expression,
            disc_panel,
            pit_mask=disc_pit,
            max_ast_depth=self.constitution.dsl.max_ast_depth,
            max_ast_nodes=self.constitution.dsl.max_ast_nodes,
        )
        asset_classes = _load_stage_asset_classes(self.stage_store, self.constitution)
        base_res = run_cross_sectional_backtest(
            scores,
            disc_panel,
            self.venue_cfg,
            self.constitution,
            cost_multiplier=1.0,
            pit_mask=disc_pit,
            asset_classes=asset_classes,
        )
        elev_res = run_cross_sectional_backtest(
            scores,
            disc_panel,
            self.venue_cfg,
            self.constitution,
            cost_multiplier=self.constitution.gates.elevated_cost_multiplier,
            pit_mask=disc_pit,
            asset_classes=asset_classes,
        )

        returns_map = self._load_returns_map()
        lib_returns = {
            pname: returns_map[rkey]
            for pname, rkey in state.admitted_trial_keys.items()
            if rkey in returns_map
        }

        state.scientific_trials += 1
        t_num = state.scientific_trials
        ret_key = f"t_{t_num}"
        returns_map[ret_key] = base_res.net_returns
        state.trial_return_keys.append(ret_key)
        self._save_returns_map(returns_map)

        verdict = evaluate_gates(
            base_result=base_res,
            elevated_result=elev_res,
            stage="discovery",
            n_trials=t_num,
            constitution=self.constitution,
            library_returns=lib_returns,
            seed=42 + t_num,
        )

        self.ledger.append(
            "TRIAL",
            {
                "trial_num": t_num,
                "name": proposal.name,
                "expression": vf.expression,
                "canonical_form": vf.canonical_form,
                "ast_hash": vf.ast_hash,
                "passed": verdict.passed,
                "failed_gates": verdict.failed_gates,
                "metrics": verdict.metrics,
                "regime_breakdown": verdict.regime_breakdown,
            },
        )

        if verdict.passed:
            state.attempts.append(
                PersistedAttempt(iteration=state.iter_idx, action=vf.canonical_form, outcome="success")
            )
            self.memory.record_prior(
                name=proposal.name,
                expression=vf.expression,
                ast_hash=vf.ast_hash,
                hypothesis=proposal.hypothesis,
                sharpe=verdict.metrics["base_net_sharpe"],
                dsr_prob=verdict.metrics["dsr_prob"],
            )
            self.memory.admit_to_library(
                name=proposal.name,
                expression=vf.expression,
                ast_hash=vf.ast_hash,
                discovery_sharpe=verdict.metrics["base_net_sharpe"],
            )
            state.admitted_trial_keys[proposal.name] = ret_key
            state.passers.append(
                CandidateRecord(
                    name=proposal.name,
                    expression=vf.expression,
                    canonical_form=vf.canonical_form,
                    ast_hash=vf.ast_hash,
                    hypothesis=proposal.hypothesis,
                    economic_rationale=proposal.economic_rationale,
                    discovery_verdict=verdict,
                )
            )
            step_status: Literal["accepted_pass", "accepted_refuted"] = "accepted_pass"
        else:
            state.attempts.append(
                PersistedAttempt(
                    iteration=state.iter_idx,
                    action=vf.canonical_form,
                    outcome="refuted",
                    error="; ".join(verdict.failed_gates),
                )
            )
            self.memory.record_refuted(
                name=proposal.name,
                expression=vf.expression,
                ast_hash=vf.ast_hash,
                failed_gates=verdict.failed_gates,
            )
            step_status = "accepted_refuted"

        self.memory.prune()
        self.memory.save(self.experience_path)
        self._save_state(state)

        return StepTrialResult(
            status=step_status,
            trial_num=t_num,
            name=proposal.name,
            expression=vf.expression,
            canonical_form=vf.canonical_form,
            verdict=verdict,
            remaining_budget=max(0, budget - state.scientific_trials),
        )

    def finalize_discovery(self) -> CampaignSummary:
        """Close Discovery, freeze top shortlist, and evaluate on Validation (NEVER opens Holdout)."""
        self.ledger.verify_chain()
        state = self._load_state()
        if state.status == "finalized":
            raise RuntimeError("Discovery has already been finalized.")

        returns_map = self._load_returns_map()
        cols = [returns_map[k] for k in state.trial_return_keys if k in returns_map]
        pbo_val: float | None = None
        if len(cols) >= 2:
            pbo_val = compute_cscv_pbo(np.column_stack(cols), n_partitions=8)

        passers = sorted(state.passers, key=lambda c: c.discovery_verdict.weakest_margin, reverse=True)
        shortlist = passers[: self.constitution.loop.shortlist_size]
        shortlist_payload = [c.model_dump() for c in shortlist]
        shortlist_hash = hashlib.sha256(
            json.dumps(shortlist_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        (self.campaign_dir / "shortlist.json").write_text(
            json.dumps(
                {"campaign_id": state.campaign_id, "shortlist_hash": shortlist_hash, "candidates": shortlist_payload},
                indent=2,
            ),
            encoding="utf-8",
        )
        self.ledger.append(
            "SHORTLIST_FROZEN",
            {"shortlist_hash": shortlist_hash, "count": len(shortlist), "names": [c.name for c in shortlist]},
        )

        validation_survivors: list[CandidateRecord] = []
        if shortlist:
            val_panel = self.stage_store.load_stage("validation")
            val_pit = build_pit_tradable_mask(val_panel, self.constitution)
            asset_classes = _load_stage_asset_classes(self.stage_store, self.constitution)
            bonf_alpha = self.constitution.gates.bootstrap_ci_alpha / len(shortlist)
            for idx, cand in enumerate(shortlist):
                scores = compile_and_eval(
                    cand.expression,
                    val_panel,
                    pit_mask=val_pit,
                    max_ast_depth=self.constitution.dsl.max_ast_depth,
                    max_ast_nodes=self.constitution.dsl.max_ast_nodes,
                )
                v_base = run_cross_sectional_backtest(
                    scores,
                    val_panel,
                    self.venue_cfg,
                    self.constitution,
                    cost_multiplier=1.0,
                    pit_mask=val_pit,
                    asset_classes=asset_classes,
                )
                v_elev = run_cross_sectional_backtest(
                    scores,
                    val_panel,
                    self.venue_cfg,
                    self.constitution,
                    cost_multiplier=self.constitution.gates.elevated_cost_multiplier,
                    pit_mask=val_pit,
                    asset_classes=asset_classes,
                )
                v_verdict = evaluate_gates(
                    base_result=v_base,
                    elevated_result=v_elev,
                    stage="validation",
                    n_trials=max(1, len(shortlist)),
                    constitution=self.constitution,
                    bootstrap_alpha_override=bonf_alpha,
                    seed=1000 + idx,
                )
                updated = cand.model_copy(update={"validation_verdict": v_verdict})
                self.ledger.append(
                    "VALIDATION_RESULT",
                    {
                        "name": cand.name,
                        "ast_hash": cand.ast_hash,
                        "passed": v_verdict.passed,
                        "failed_gates": v_verdict.failed_gates,
                        "metrics": v_verdict.metrics,
                        "regime_breakdown": v_verdict.regime_breakdown,
                    },
                )
                if v_verdict.passed:
                    validation_survivors.append(updated)

        if validation_survivors:
            (self.campaign_dir / "validation_survivors.json").write_text(
                json.dumps([c.model_dump() for c in validation_survivors], indent=2),
                encoding="utf-8",
            )

        state.status = "finalized"
        self._save_state(state)

        summary_status = (
            "holdout_ready"
            if validation_survivors
            else ("breaker_tripped" if state.breaker_reason else "no_survivors")
        )
        summary = CampaignSummary(
            campaign_id=state.campaign_id,
            status=summary_status,
            contract_hash=state.contract_hash,
            scientific_trials=state.scientific_trials,
            refusals=state.refusals,
            discovery_passers=len(passers),
            shortlist=shortlist,
            validation_survivors=validation_survivors,
            cscv_pbo=pbo_val,
            breaker_reason=state.breaker_reason,
            ledger_last_hash=self.ledger.last_hash,
            shortlist_hash=shortlist_hash,
        )
        (self.campaign_dir / "summary.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")
        return summary

    def get_status(self) -> dict[str, Any]:
        self.ledger.verify_chain()
        state = self._load_state()
        return {
            "campaign_id": state.campaign_id,
            "status": state.status,
            "contract_hash": state.contract_hash,
            "scientific_trials": state.scientific_trials,
            "trial_budget": self.constitution.loop.trial_budget,
            "remaining_budget": max(0, self.constitution.loop.trial_budget - state.scientific_trials),
            "refusals": state.refusals,
            "discovery_passers": [c.name for c in state.passers],
            "ledger_last_hash": self.ledger.last_hash,
            "memory": self.memory.compact_summary(),
        }
