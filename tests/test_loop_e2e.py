"""End-to-end test for BoundedResearchLoop + one-use holdout on synthetic perpetual dataset."""

from __future__ import annotations

import pytest

from perp_quant.config import load_constitution, load_venue
from perp_quant.data.splits import HoldoutAlreadySpentError
from perp_quant.data.synthetic import generate_synthetic_perp_dataset
from perp_quant.loop.ledger import TrialLedger
from perp_quant.loop.proposer import HeuristicEvolutionProposer
from perp_quant.loop.runner import BoundedResearchLoop, run_one_use_holdout


def test_bounded_loop_end_to_end(tmp_path) -> None:
    data_dir = tmp_path / "data"
    camp_dir = tmp_path / "campaign"
    store = generate_synthetic_perp_dataset(data_dir, venue="BINANCE", n_symbols=12, n_bars=1800, seed=42)

    const = load_constitution()
    venue = load_venue("BINANCE")
    proposer = HeuristicEvolutionProposer()

    loop = BoundedResearchLoop(
        stage_store=store,
        campaign_dir=camp_dir,
        constitution=const,
        venue_cfg=venue,
        proposer=proposer,
        campaign_id="e2e_test_camp",
    )
    summary = loop.run()

    assert summary.scientific_trials >= 5
    assert summary.discovery_passers >= 1, f"Expected planted alpha to pass discovery; summary={summary}"
    assert summary.status == "holdout_ready", f"Expected validation survivor; summary={summary}"
    assert len(summary.validation_survivors) >= 1

    # Verify ledger integrity
    ledger = TrialLedger(camp_dir / "ledger.jsonl")
    assert ledger.verify_chain() is True
    assert ledger.count_scientific_trials() == summary.scientific_trials
    assert (camp_dir / "experience.json").exists()
    assert (camp_dir / "shortlist.json").exists()

    # Explicitly unlock one-use holdout
    finding = run_one_use_holdout(camp_dir, store, const, venue)
    assert finding.authority == "research_only"
    assert finding.execution_authorized is False
    assert finding.status == "certified", f"Expected planted alpha certified on holdout; finding={finding}"
    assert finding.winner is not None
    assert (camp_dir / "holdout_finding.json").exists()

    # Re-opening holdout MUST raise HoldoutAlreadySpentError
    with pytest.raises(HoldoutAlreadySpentError):
        run_one_use_holdout(camp_dir, store, const, venue)
