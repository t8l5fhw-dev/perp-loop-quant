"""Bounded evolutionary R&D loop orchestrator with hash-chained ledger, gates, and one-use holdout."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from perp_quant.backtest.engine import build_pit_tradable_mask, run_cross_sectional_backtest
from perp_quant.backtest.gates import GateVerdict, evaluate_gates
from perp_quant.backtest.metrics import compute_cscv_pbo
from perp_quant.config import ConstitutionConfig, VenueConfig, combined_contract_hash
from perp_quant.data.splits import StageStore
from perp_quant.dsl.operators import registry_fingerprint
from perp_quant.dsl.validator import FactorASTValidator, FactorValidationError, ast_similarity
from perp_quant.loop.circuit_breaker import AttemptRecord, CircuitBreaker
from perp_quant.loop.experience import ExperienceMemory
from perp_quant.loop.ledger import TrialLedger
from perp_quant.loop.proposer import (
    FactorProposal,
    MockSemanticAuditor,
    ProposerProtocol,
    SemanticAuditorProtocol,
)


class CandidateRecord(BaseModel):
    name: str
    expression: str
    canonical_form: str
    ast_hash: str
    hypothesis: str
    economic_rationale: str
    discovery_verdict: GateVerdict
    validation_verdict: GateVerdict | None = None


class CampaignSummary(BaseModel):
    campaign_id: str
    status: str  # "holdout_ready", "no_survivors", "breaker_tripped"
    contract_hash: str
    scientific_trials: int
    refusals: int
    discovery_passers: int
    shortlist: list[CandidateRecord] = Field(default_factory=list)
    validation_survivors: list[CandidateRecord] = Field(default_factory=list)
    cscv_pbo: float | None = None
    breaker_reason: str | None = None
    ledger_last_hash: str = ""
    shortlist_hash: str | None = None


class HoldoutFinding(BaseModel):
    campaign_id: str
    status: str  # "certified" | "rejected"
    authority: str = "research_only"
    execution_authorized: bool = False
    contract_hash: str
    manifest_hash: str
    shortlist_hash: str
    ledger_last_hash: str
    evaluated_at: str
    winner: CandidateRecord | None = None
    results: list[dict[str, Any]] = Field(default_factory=list)


class BoundedResearchLoop:
    """Runs bounded Discovery -> Shortlist -> Validation and pauses at holdout_ready."""

    def __init__(
        self,
        stage_store: StageStore,
        campaign_dir: Path | str,
        constitution: ConstitutionConfig,
        venue_cfg: VenueConfig,
        proposer: ProposerProtocol,
        auditor: SemanticAuditorProtocol | None = None,
        campaign_id: str | None = None,
    ):
        self.stage_store = stage_store
        self.campaign_dir = Path(campaign_dir)
        self.campaign_dir.mkdir(parents=True, exist_ok=True)
        self.constitution = constitution
        self.venue_cfg = venue_cfg
        self.proposer = proposer
        self.auditor = auditor or MockSemanticAuditor()
        self.campaign_id = campaign_id or f"camp_{venue_cfg.name.lower()}"

        self.ledger = TrialLedger(self.campaign_dir / "ledger.jsonl")
        self.experience_path = self.campaign_dir / "experience.json"
        self.memory = ExperienceMemory.load(self.experience_path)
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

    def _freeze_contract(self) -> str:
        manifest = self.stage_store.verify_integrity()
        c_hash = combined_contract_hash(
            self.constitution,
            self.venue_cfg,
            extra={
                "manifest_hash": manifest.manifest_hash,
                "operator_registry": registry_fingerprint(),
                "campaign_id": self.campaign_id,
            },
        )
        contract_path = self.campaign_dir / "campaign_contract.json"
        contract_payload = {
            "campaign_id": self.campaign_id,
            "contract_hash": c_hash,
            "manifest_hash": manifest.manifest_hash,
            "operator_registry_hash": registry_fingerprint(),
            "constitution": self.constitution.model_dump(),
            "venue": self.venue_cfg.model_dump(),
            "frozen_at": datetime.now(UTC).isoformat(),
        }
        contract_path.write_text(json.dumps(contract_payload, indent=2, sort_keys=True), encoding="utf-8")
        if self.ledger.count_event("CONTRACT_FROZEN") == 0:
            self.ledger.append("CONTRACT_FROZEN", {"contract_hash": c_hash, "manifest_hash": manifest.manifest_hash})
        return c_hash

    def run(self) -> CampaignSummary:
        contract_hash = self._freeze_contract()
        discovery_panel = self.stage_store.load_stage("discovery")
        discovery_pit = build_pit_tradable_mask(discovery_panel, self.constitution)

        attempts: list[AttemptRecord] = []
        tokens_used = 0
        seen_hashes: set[str] = set(self.memory.seen_hashes())
        seen_validated = []
        library_returns: dict[str, np.ndarray] = {}
        trial_sharpes: list[float] = []
        trial_returns_cols: list[np.ndarray] = []
        passers: list[CandidateRecord] = []
        refusals = 0
        scientific_trials = 0
        breaker_reason: str | None = None

        budget = self.constitution.loop.trial_budget
        max_attempts = budget * 2
        iter_idx = 0

        while scientific_trials < budget and iter_idx < max_attempts:
            decision = self.breaker.check(attempts, cumulative_tokens=tokens_used)
            if decision.tripped:
                breaker_reason = f"{decision.trigger}: {decision.reason}"
                self.ledger.append("BREAKER_TRIPPED", {"trigger": decision.trigger, "reason": decision.reason})
                break

            try:
                proposal = self.proposer.propose(iter_idx, self.memory)
            except Exception as exc:
                refusals += 1
                iter_idx += 1
                err_msg = f"Proposer error: {exc}"
                attempts.append(AttemptRecord(iter_idx, "propose", "error", err_msg, 0))
                self.ledger.append("REFUSAL", {"name": "proposer_error", "expr": "", "reason": err_msg})
                continue

            iter_idx += 1
            tokens_used += proposal.tokens_used

            # 1. Semantic alignment audit (cannot override numerical gates)
            try:
                audit = self.auditor.audit(proposal)
            except Exception as exc:
                refusals += 1
                err_msg = f"Auditor error: {exc}"
                attempts.append(AttemptRecord(iter_idx, proposal.expression, "error", err_msg, proposal.tokens_used))
                self.ledger.append("REFUSAL", {"name": proposal.name, "expr": proposal.expression, "reason": err_msg})
                continue

            tokens_used += audit.tokens_used
            if not audit.aligned:
                refusals += 1
                attempts.append(AttemptRecord(iter_idx, proposal.expression, "error", audit.reason, proposal.tokens_used))
                self.ledger.append("REFUSAL", {"name": proposal.name, "expr": proposal.expression, "reason": audit.reason})
                continue

            # 2. Structural AST validation (anti-leakage + complexity)
            try:
                vf = self.validator.validate(proposal.expression)
            except FactorValidationError as exc:
                refusals += 1
                err_msg = str(exc)
                attempts.append(AttemptRecord(iter_idx, proposal.expression, "error", err_msg, proposal.tokens_used))
                self.ledger.append("REFUSAL", {"name": proposal.name, "expr": proposal.expression, "reason": err_msg})
                continue

            # 3. Canonical deduplication & AST novelty check (does NOT spend a scientific trial)
            if vf.ast_hash in seen_hashes:
                refusals += 1
                reason = f"Duplicate canonical AST: {vf.canonical_form}"
                attempts.append(AttemptRecord(iter_idx, proposal.expression, "error", reason, proposal.tokens_used))
                self.ledger.append("REFUSAL", {"name": proposal.name, "expr": proposal.expression, "reason": reason})
                continue

            max_sim = 0.0
            for prev_vf in seen_validated:
                sim = ast_similarity(vf, prev_vf)
                if sim > max_sim:
                    max_sim = sim
            novelty_dist = 1.0 - max_sim
            if seen_validated and novelty_dist < self.constitution.dsl.min_ast_novelty_jaccard_dist:
                refusals += 1
                reason = f"Near-duplicate AST novelty={novelty_dist:.3f} < {self.constitution.dsl.min_ast_novelty_jaccard_dist:.3f}"
                attempts.append(AttemptRecord(iter_idx, proposal.expression, "error", reason, proposal.tokens_used))
                self.ledger.append("REFUSAL", {"name": proposal.name, "expr": proposal.expression, "reason": reason})
                continue

            seen_hashes.add(vf.ast_hash)
            seen_validated.append(vf)

            # 4. Scientific trial on DISCOVERY only
            scores = self._safe_eval(vf.expression, discovery_panel, discovery_pit)
            base_res = run_cross_sectional_backtest(
                scores, discovery_panel, self.venue_cfg, self.constitution, cost_multiplier=1.0, pit_mask=discovery_pit
            )
            elev_res = run_cross_sectional_backtest(
                scores,
                discovery_panel,
                self.venue_cfg,
                self.constitution,
                cost_multiplier=self.constitution.gates.elevated_cost_multiplier,
                pit_mask=discovery_pit,
            )
            scientific_trials += 1
            trial_returns_cols.append(base_res.net_returns)

            # Evaluate with running trial count (DSR penalizes cumulative search intensity)
            verdict = evaluate_gates(
                base_result=base_res,
                elevated_result=elev_res,
                stage="discovery",
                n_trials=scientific_trials,
                constitution=self.constitution,
                library_returns=library_returns,
                seed=42 + scientific_trials,
            )
            trial_sharpes.append(verdict.metrics["base_net_sharpe"])

            self.ledger.append(
                "TRIAL",
                {
                    "trial_num": scientific_trials,
                    "name": proposal.name,
                    "expression": vf.expression,
                    "canonical_form": vf.canonical_form,
                    "ast_hash": vf.ast_hash,
                    "passed": verdict.passed,
                    "failed_gates": verdict.failed_gates,
                    "metrics": verdict.metrics,
                },
            )

            if verdict.passed:
                attempts.append(AttemptRecord(iter_idx, vf.canonical_form, "success", None, proposal.tokens_used))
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
                library_returns[proposal.name] = base_res.net_returns
                passers.append(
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
            else:
                attempts.append(
                    AttemptRecord(
                        iter_idx,
                        vf.canonical_form,
                        "refuted",
                        "; ".join(verdict.failed_gates),
                        proposal.tokens_used,
                    )
                )
                self.memory.record_refuted(
                    name=proposal.name,
                    expression=vf.expression,
                    ast_hash=vf.ast_hash,
                    failed_gates=verdict.failed_gates,
                )

        # Anti-rot prune and persist memory
        self.memory.prune()
        self.memory.save(self.experience_path)

        # Compute CSCV/PBO across all scientific trials
        pbo_val: float | None = None
        if len(trial_returns_cols) >= 2:
            mat = np.column_stack(trial_returns_cols)
            pbo_val = compute_cscv_pbo(mat, n_partitions=8)

        # Rank discovery passers by weakest_margin, freeze top shortlist_size (<=3)
        passers.sort(key=lambda c: c.discovery_verdict.weakest_margin, reverse=True)
        shortlist = passers[: self.constitution.loop.shortlist_size]

        shortlist_payload = [c.model_dump() for c in shortlist]
        shortlist_hash = hashlib.sha256(
            json.dumps(shortlist_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        (self.campaign_dir / "shortlist.json").write_text(
            json.dumps(
                {"campaign_id": self.campaign_id, "shortlist_hash": shortlist_hash, "candidates": shortlist_payload},
                indent=2,
            ),
            encoding="utf-8",
        )
        self.ledger.append(
            "SHORTLIST_FROZEN",
            {"shortlist_hash": shortlist_hash, "count": len(shortlist), "names": [c.name for c in shortlist]},
        )

        # Evaluate shortlist on VALIDATION stage (with Bonferroni-adjusted bootstrap alpha)
        validation_survivors: list[CandidateRecord] = []
        if shortlist:
            val_panel = self.stage_store.load_stage("validation")
            val_pit = build_pit_tradable_mask(val_panel, self.constitution)
            bonf_alpha = self.constitution.gates.bootstrap_ci_alpha / len(shortlist)
            for idx, cand in enumerate(shortlist):
                scores = self._safe_eval(cand.expression, val_panel, val_pit)
                v_base = run_cross_sectional_backtest(
                    scores, val_panel, self.venue_cfg, self.constitution, cost_multiplier=1.0, pit_mask=val_pit
                )
                v_elev = run_cross_sectional_backtest(
                    scores,
                    val_panel,
                    self.venue_cfg,
                    self.constitution,
                    cost_multiplier=self.constitution.gates.elevated_cost_multiplier,
                    pit_mask=val_pit,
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
                    },
                )
                if v_verdict.passed:
                    validation_survivors.append(updated)

        status = "holdout_ready" if validation_survivors else ("breaker_tripped" if breaker_reason else "no_survivors")
        if validation_survivors:
            (self.campaign_dir / "validation_survivors.json").write_text(
                json.dumps([c.model_dump() for c in validation_survivors], indent=2),
                encoding="utf-8",
            )

        summary = CampaignSummary(
            campaign_id=self.campaign_id,
            status=status,
            contract_hash=contract_hash,
            scientific_trials=scientific_trials,
            refusals=refusals,
            discovery_passers=len(passers),
            shortlist=shortlist,
            validation_survivors=validation_survivors,
            cscv_pbo=pbo_val,
            breaker_reason=breaker_reason,
            ledger_last_hash=self.ledger.last_hash,
            shortlist_hash=shortlist_hash,
        )
        (self.campaign_dir / "summary.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")
        return summary

    def _safe_eval(self, expr: str, panel: Any, pit_mask: np.ndarray) -> np.ndarray:
        from perp_quant.dsl.validator import compile_and_eval

        return compile_and_eval(
            expr,
            panel,
            pit_mask=pit_mask,
            max_ast_depth=self.constitution.dsl.max_ast_depth,
            max_ast_nodes=self.constitution.dsl.max_ast_nodes,
        )


def run_one_use_holdout(
    campaign_dir: Path | str,
    stage_store: StageStore,
    constitution: ConstitutionConfig,
    venue_cfg: VenueConfig,
) -> HoldoutFinding:
    """Explicitly unlock the final holdout EXACTLY ONCE and emit a portable research-only finding."""
    cdir = Path(campaign_dir)
    ledger = TrialLedger(cdir / "ledger.jsonl")
    ledger.verify_chain()

    contract = json.loads((cdir / "campaign_contract.json").read_text(encoding="utf-8"))
    shortlist_meta = json.loads((cdir / "shortlist.json").read_text(encoding="utf-8"))
    survivors_path = cdir / "validation_survivors.json"
    if not survivors_path.exists():
        raise RuntimeError(f"No validation survivors found at {survivors_path}; refusing to spend holdout.")

    survivors = [CandidateRecord.model_validate(x) for x in json.loads(survivors_path.read_text(encoding="utf-8"))]
    if not survivors:
        raise RuntimeError("Empty validation survivors list; refusing to spend holdout.")

    campaign_id = contract["campaign_id"]
    shortlist_hash = shortlist_meta["shortlist_hash"]

    # Irreversibly consumes holdout via atomic fsynced receipt BEFORE reading data
    holdout_panel = stage_store.open_holdout(
        campaign_id=campaign_id, shortlist_hash=shortlist_hash, ledger=ledger
    )
    holdout_pit = build_pit_tradable_mask(holdout_panel, constitution)
    manifest = stage_store.load_manifest()
    asset_classes: dict[str, str] | None = None
    if constitution.portfolio.sleeve_weights:
        ac_path = stage_store.root_dir / "asset_classes.json"
        if ac_path.exists():
            asset_classes = json.loads(ac_path.read_text(encoding="utf-8"))

    from perp_quant.dsl.validator import compile_and_eval

    results: list[dict[str, Any]] = []
    certified: list[tuple[CandidateRecord, GateVerdict]] = []

    for idx, cand in enumerate(survivors):
        scores = compile_and_eval(
            cand.expression,
            holdout_panel,
            pit_mask=holdout_pit,
            max_ast_depth=constitution.dsl.max_ast_depth,
            max_ast_nodes=constitution.dsl.max_ast_nodes,
        )
        h_base = run_cross_sectional_backtest(
            scores,
            holdout_panel,
            venue_cfg,
            constitution,
            cost_multiplier=1.0,
            pit_mask=holdout_pit,
            asset_classes=asset_classes,
        )
        h_elev = run_cross_sectional_backtest(
            scores,
            holdout_panel,
            venue_cfg,
            constitution,
            cost_multiplier=constitution.gates.elevated_cost_multiplier,
            pit_mask=holdout_pit,
            asset_classes=asset_classes,
        )
        h_verdict = evaluate_gates(
            base_result=h_base,
            elevated_result=h_elev,
            stage="holdout",
            n_trials=len(survivors),
            constitution=constitution,
            seed=9000 + idx,
        )
        rec = {
            "name": cand.name,
            "expression": cand.expression,
            "ast_hash": cand.ast_hash,
            "passed": h_verdict.passed,
            "failed_gates": h_verdict.failed_gates,
            "metrics": h_verdict.metrics,
        }
        results.append(rec)
        ledger.append("HOLDOUT_RESULT", rec)
        if h_verdict.passed:
            certified.append((cand, h_verdict))

    certified.sort(key=lambda pair: pair[1].weakest_margin, reverse=True)
    winner = certified[0][0] if certified else None
    finding = HoldoutFinding(
        campaign_id=campaign_id,
        status="certified" if winner is not None else "rejected",
        authority="research_only",
        execution_authorized=False,
        contract_hash=contract["contract_hash"],
        manifest_hash=manifest.manifest_hash,
        shortlist_hash=shortlist_hash,
        ledger_last_hash=ledger.last_hash,
        evaluated_at=datetime.now(UTC).isoformat(),
        winner=winner,
        results=results,
    )
    (cdir / "holdout_finding.json").write_text(finding.model_dump_json(indent=2), encoding="utf-8")
    return finding
