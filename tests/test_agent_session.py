"""Tests for keyless step-wise AgentCampaignSession."""

from __future__ import annotations

import pytest

from perp_quant.config import load_constitution, load_venue
from perp_quant.data.splits import HoldoutAlreadySpentError
from perp_quant.data.synthetic import generate_synthetic_perp_dataset
from perp_quant.loop.ledger import TrialLedger
from perp_quant.loop.runner import run_one_use_holdout
from perp_quant.loop.session import AgentCampaignSession


def test_agent_session_init_refusal_budget_and_finalize(tmp_path) -> None:
    data_dir = tmp_path / "data"
    camp_dir = tmp_path / "camp"
    store = generate_synthetic_perp_dataset(data_dir, venue="BINANCE", n_symbols=12, n_bars=1800, seed=42)

    const = load_constitution().model_copy(deep=True)
    const.loop.trial_budget = 2
    venue = load_venue("BINANCE")

    session = AgentCampaignSession(
        stage_store=store,
        campaign_dir=camp_dir,
        constitution=const,
        venue_cfg=venue,
        campaign_id="agent_test_01",
    )

    diag = session.init_campaign()
    assert diag.n_bars == 1080
    assert diag.trial_budget == 2
    assert (camp_dir / "campaign_contract.json").exists()
    assert (camp_dir / "session_state.json").exists()

    # Invalid AST refusal must NOT spend scientific trial budget
    ref1 = session.step_trial(
        name="bad_lookahead",
        expression="ts_delta(close, -1)",
        hypothesis="Invalid test",
        economic_rationale="Should be blocked by validator",
    )
    assert ref1.status == "refused"
    assert ref1.remaining_budget == 2

    # Valid trial #1 (planted alpha)
    t1 = session.step_trial(
        name="funding_carry_6",
        expression="-cs_zscore(ts_mean(funding_rate, 6))",
        hypothesis="High funding unwinds",
        economic_rationale="Carry reversal",
    )
    assert t1.status == "accepted_pass"
    assert t1.trial_num == 1
    assert t1.remaining_budget == 1

    # Duplicate AST must be refused without spending budget
    dup = session.step_trial(
        name="dup_funding_carry",
        expression="neg(cs_zscore(ts_mean(funding_rate, 6)))",
        hypothesis="Duplicate test",
        economic_rationale="Should be deduped",
    )
    assert dup.status == "refused"
    assert dup.remaining_budget == 1

    # Valid distinct trial #2 reaches budget limit
    t2 = session.step_trial(
        name="oi_corr_12",
        expression="neg(cs_rank(ts_corr(open_interest, ret_1, 12)))",
        hypothesis="OI buildup fades",
        economic_rationale="Leverage unwind",
    )
    assert t2.trial_num == 2
    assert t2.remaining_budget == 0

    # Budget enforced
    with pytest.raises(RuntimeError, match="exhausted"):
        session.step_trial(
            name="over_budget",
            expression="cs_rank(ts_ret(close, 18))",
            hypothesis="Over budget",
            economic_rationale="Should fail closed",
        )

    status = session.get_status()
    assert status["scientific_trials"] == 2
    assert status["refusals"] == 2

    summary = session.finalize_discovery()
    assert summary.status == "holdout_ready"
    assert len(summary.validation_survivors) >= 1
    assert TrialLedger(camp_dir / "ledger.jsonl").verify_chain() is True

    # Further step_trial blocked after finalization
    with pytest.raises(RuntimeError, match="closed"):
        session.step_trial(
            name="after_close",
            expression="cs_rank(basis)",
            hypothesis="Too late",
            economic_rationale="Must fail",
        )

    # One-use holdout works cleanly on agent session artifacts
    finding = run_one_use_holdout(camp_dir, store, const, venue)
    assert finding.status == "certified"
    assert finding.execution_authorized is False
    with pytest.raises(HoldoutAlreadySpentError):
        run_one_use_holdout(camp_dir, store, const, venue)
