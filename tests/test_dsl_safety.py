"""Tests for causal DSL safety, AST restrictions, causal invariance, and similarity detection."""

from __future__ import annotations

import numpy as np
import pytest

from perp_quant.data.synthetic import generate_synthetic_perp_dataset
from perp_quant.dsl.validator import (
    FactorASTValidator,
    FactorValidationError,
    ast_similarity,
    compile_and_eval,
)


@pytest.mark.parametrize(
    "bad_expr",
    [
        "ts_delta(close, -1)",  # negative lag (look-ahead)
        "ts_ret(close, 0)",  # zero lag
        "ts_mean(close, 1)",  # window < 2
        "ts_mean(close, -5)",  # negative window
        "ts_mean(close, 999)",  # window > MAX_WINDOW
        "close[0]",  # Subscript
        "close.shift(-1)",  # Attribute
        "__import__('os').system('ls')",  # Import / builtins
        "(lambda x: x)(close)",  # Lambda
        "[x for x in close]",  # ListComp
        "unknown_op(close, 3)",  # Disallowed operator
        "unknown_field + 1",  # Disallowed field
        "cs_zscore(funding_rate, extra=1)",  # Keyword args
        "1 + 2",  # No data field referenced
        "neg(neg(neg(neg(neg(neg(close))))))",  # Exceeds max_ast_depth=5
    ],
)
def test_validator_rejects_unsafe_expressions(bad_expr: str) -> None:
    validator = FactorASTValidator(max_ast_depth=5, max_ast_nodes=25)
    with pytest.raises(FactorValidationError):
        validator.validate(bad_expr)


def test_validator_rejects_excessive_nodes() -> None:
    validator = FactorASTValidator(max_ast_depth=10, max_ast_nodes=5)
    with pytest.raises(FactorValidationError, match="node count"):
        validator.validate("add(ts_mean(close, 3), ts_mean(funding_rate, 4))")


def test_causal_invariance_future_mutation(tmp_path) -> None:
    store = generate_synthetic_perp_dataset(tmp_path / "data", n_symbols=8, n_bars=120, seed=7)
    panel = store.load_stage("discovery")
    expr = "add(neg(cs_zscore(ts_mean(funding_rate, 6))), mul(-0.5, cs_zscore(ts_ret(close, 3))))"

    orig = compile_and_eval(expr, panel)

    # Mutate all future bars after cutoff k=40 wildly
    k = 40
    panel_mut = panel.slice_bars(0, panel.n_bars)
    panel_mut.close[k + 1 :] *= 50.0
    panel_mut.funding_rate[k + 1 :] = 0.09
    panel_mut.volume[k + 1 :] *= 100.0
    panel_mut.basis[k + 1 :] = -0.5

    mutated = compile_and_eval(expr, panel_mut)

    np.testing.assert_allclose(orig[: k + 1], mutated[: k + 1], rtol=0.0, atol=0.0, equal_nan=True)


def test_ast_canonical_hash_and_similarity() -> None:
    v = FactorASTValidator()
    a = v.validate("add(cs_zscore(funding_rate), cs_zscore(basis))")
    b = v.validate("add(cs_zscore(basis), cs_zscore(funding_rate))")
    assert a.ast_hash == b.ast_hash  # Commutative canonicalization

    near_a = v.validate("neg(cs_zscore(ts_mean(funding_rate, 6)))")
    near_b = v.validate("neg(cs_zscore(ts_mean(funding_rate, 7)))")
    far = v.validate("cs_rank(ts_corr(open_interest, ret_1, 12))")

    sim_near = ast_similarity(near_a, near_b)
    sim_far = ast_similarity(near_a, far)
    assert sim_near >= 0.50
    assert sim_far < 0.20
    assert sim_near > sim_far
