"""Tests for DSR trial penalty, tamper-evident ledger, one-use holdout, circuit breaker semantics, and path gate."""

from __future__ import annotations

import json

import numpy as np
import pytest

from perp_quant.backtest.metrics import compute_deflated_sharpe_ratio
from perp_quant.config import check_path_gate, load_gate, load_venue
from perp_quant.data.splits import HoldoutAlreadySpentError
from perp_quant.data.synthetic import generate_synthetic_perp_dataset
from perp_quant.loop.circuit_breaker import AttemptRecord, CircuitBreaker, normalize_error_signature
from perp_quant.loop.ledger import LedgerTamperError, TrialLedger


def test_dsr_decreases_strictly_with_trial_count() -> None:
    rng = np.random.default_rng(123)
    returns = rng.normal(0.0005, 0.01, size=600)
    dsr_1 = compute_deflated_sharpe_ratio(returns, n_trials=1)
    dsr_10 = compute_deflated_sharpe_ratio(returns, n_trials=10)
    dsr_100 = compute_deflated_sharpe_ratio(returns, n_trials=100)
    assert dsr_1 > dsr_10 > dsr_100


def test_ledger_detects_tampering(tmp_path) -> None:
    lpath = tmp_path / "ledger.jsonl"
    ledger = TrialLedger(lpath)
    ledger.append("CONTRACT_FROZEN", {"hash": "abc"})
    ledger.append("TRIAL", {"trial_num": 1, "sharpe": 1.2})
    ledger.append("TRIAL", {"trial_num": 2, "sharpe": 1.8})
    assert ledger.verify_chain() is True

    lines = lpath.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[1])
    rec["payload"]["sharpe"] = 9.9
    lines[1] = json.dumps(rec)
    lpath.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(LedgerTamperError):
        TrialLedger(lpath)


def test_one_use_holdout_receipt_enforced(tmp_path) -> None:
    store = generate_synthetic_perp_dataset(tmp_path / "data", n_symbols=8, n_bars=90, seed=11)
    ledger = TrialLedger(tmp_path / "ledger.jsonl")

    with pytest.raises(PermissionError):
        store.load_stage("holdout")  # type: ignore[arg-type]

    panel = store.open_holdout("camp_test", "shortlist123", ledger=ledger)
    assert panel.n_bars > 0
    assert store.is_holdout_spent("camp_test") is True
    assert ledger.count_event("HOLDOUT_RECEIPT") == 1

    with pytest.raises(HoldoutAlreadySpentError):
        store.open_holdout("camp_test", "shortlist123", ledger=ledger)


def test_circuit_breaker_decouples_errors_from_refuted_trials() -> None:
    cb = CircuitBreaker(
        max_stagnation=3,
        max_frustration=3,
        max_no_progress=5,
        max_tokens=1000,
        max_iterations=20,
        similarity_threshold=0.85,
    )
    s1 = normalize_error_signature("2026-12-24T12:00:00Z Error at /a/b/foo.py:42 ptr 0xdeadbeef")
    s2 = normalize_error_signature("2026-12-25T09:11:22Z Error at /x/y/foo.py:99 ptr 0x12345678")
    assert s1 == s2

    # 1. Operational stagnation trips
    stag = [
        AttemptRecord(1, "act_one_alpha", "error", "Error at foo.py:10 timeout 0x111"),
        AttemptRecord(2, "act_two_beta", "error", "Error at foo.py:22 timeout 0x222"),
        AttemptRecord(3, "act_three_gamma", "error", "Error at foo.py:33 timeout 0x333"),
    ]
    assert cb.check(stag).trigger == "stagnation"

    # 2. Honest scientific refutations on DIVERSE hypotheses MUST NOT trip stagnation or no_progress!
    diverse_refuted = [
        AttemptRecord(1, "cs_zscore(ts_ret(close, 6))", "refuted", "dsr_prob < 0.65"),
        AttemptRecord(2, "neg(cs_rank(ts_corr(open_interest, ret_1, 12)))", "refuted", "dsr_prob < 0.65"),
        AttemptRecord(3, "neg(cs_zscore(decay_linear(basis, 8)))", "refuted", "dsr_prob < 0.65"),
        AttemptRecord(4, "cs_rank(ts_mean(quote_volume, 18))", "refuted", "dsr_prob < 0.65"),
        AttemptRecord(5, "neg(cs_zscore(safe_div(sub(close, mark_price), mark_price)))", "refuted", "dsr_prob < 0.65"),
        AttemptRecord(6, "neg(cs_rank(ts_rank(funding_rate, 18)))", "refuted", "dsr_prob < 0.65"),
    ]
    assert cb.check(diverse_refuted).tripped is False

    # 3. Repeated near-identical refuted tweaks STILL trip frustration
    frust = [
        AttemptRecord(1, "neg(cs_zscore(ts_mean(funding_rate, 6)))", "refuted", "err_a"),
        AttemptRecord(2, "neg(cs_zscore(ts_mean(funding_rate, 7)))", "refuted", "err_b"),
        AttemptRecord(3, "neg(cs_zscore(ts_mean(funding_rate, 8)))", "refuted", "err_c"),
    ]
    assert cb.check(frust).trigger == "frustration"

    # 4. Consecutive distinct operational errors trip no_progress
    distinct_actions = [
        "ts_mean(funding_rate, 6)",
        "cs_rank(open_interest)",
        "decay_linear(basis, 10)",
        "log1p_abs(quote_volume)",
        "abs_val(sub(close, mark_price))",
    ]
    noprog = [
        AttemptRecord(i + 1, act, "error", f"unique_error_{i}_{'abc' * (i + 1)}")
        for i, act in enumerate(distinct_actions)
    ]
    assert cb.check(noprog).trigger == "no_progress"

    # 5. Token budget hard cap
    tok = [AttemptRecord(1, "ok_act", "success", None, tokens_used=1200)]
    assert cb.check(tok).trigger == "token_budget"


def test_path_gate_blocks_dotfiles_and_denylist() -> None:
    gate = load_gate()
    assert check_path_gate([".env"], gate).allowed is False
    assert check_path_gate([".secrets/prod.json"], gate).allowed is False
    assert check_path_gate(["config/constitution.yaml"], gate).allowed is False
    assert check_path_gate(["src/perp_quant/backtest/gates.py"], gate).allowed is False
    assert check_path_gate(["src/perp_quant/watchdog/kill_switch.py"], gate).allowed is False
    assert check_path_gate(["strategies/candidates/alpha_1.json"], gate, require_allowlist=True).allowed is True
    assert check_path_gate(["src/other.py"], gate, require_allowlist=True).allowed is False


def test_hyperliquid_deferred_in_load_venue() -> None:
    with pytest.raises(ValueError, match="deferred"):
        load_venue("HYPERLIQUID")
