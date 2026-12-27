"""AST static validator, canonical deduplication, novelty metric, and safe recursive evaluator."""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from perp_quant.data.schema import PerpPanel
from perp_quant.dsl.operators import ALLOWED_FIELDS, OPERATOR_REGISTRY, call_operator

MAX_WINDOW = 180


class FactorValidationError(ValueError):
    """Raised when a factor expression violates the causal DSL safety contract."""


@dataclass(frozen=True)
class ValidatedFactor:
    expression: str
    canonical_form: str
    ast_hash: str
    depth: int
    node_count: int
    fields_used: frozenset[str]
    operators_used: frozenset[str]
    tokens: tuple[str, ...]
    tree: ast.Expression


def _trigrams(tokens: tuple[str, ...] | str) -> set[str]:
    if isinstance(tokens, str):
        s = f"  {tokens}  "
        return {s[i : i + 3] for i in range(max(0, len(s) - 2))}
    if len(tokens) < 3:
        return {"|".join(tokens)}
    return {"|".join(tokens[i : i + 3]) for i in range(len(tokens) - 2)}


def ast_similarity(expr_a: str | ValidatedFactor, expr_b: str | ValidatedFactor) -> float:
    """Compute Jaccard similarity over canonical AST token trigrams."""
    if isinstance(expr_a, str):
        expr_a = FactorASTValidator().validate(expr_a)
    if isinstance(expr_b, str):
        expr_b = FactorASTValidator().validate(expr_b)
    ta = _trigrams(expr_a.tokens)
    tb = _trigrams(expr_b.tokens)
    if not ta and not tb:
        return 1.0
    union = len(ta | tb)
    return len(ta & tb) / union if union > 0 else 0.0


def _const_number(node: ast.AST) -> int | float:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _const_number(node.operand)
        return -inner
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _const_number(node.operand)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    raise FactorValidationError(f"Expected numeric literal, got {type(node).__name__}")


def _is_int_literal(node: ast.AST) -> int:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        val = _is_int_literal(node.operand)
        return -val
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    raise FactorValidationError(f"Window/lag argument must be an integer literal, got {ast.dump(node)}")


class FactorASTValidator:
    """Validates factor expressions strictly against the read-only causal operator registry."""

    def __init__(self, max_ast_depth: int = 5, max_ast_nodes: int = 25):
        self.max_ast_depth = max_ast_depth
        self.max_ast_nodes = max_ast_nodes

    def validate(self, expr: str) -> ValidatedFactor:
        if not expr or not expr.strip():
            raise FactorValidationError("Factor expression is empty")
        try:
            tree = ast.parse(expr.strip(), mode="eval")
        except SyntaxError as exc:
            raise FactorValidationError(f"Invalid expression syntax: {exc}") from exc

        fields_used: set[str] = set()
        ops_used: set[str] = set()
        tokens: list[str] = []
        node_count = 0

        def walk(node: ast.AST, depth: int) -> str:
            nonlocal node_count
            node_count += 1
            if node_count > self.max_ast_nodes:
                raise FactorValidationError(
                    f"AST node count exceeds max_ast_nodes={self.max_ast_nodes}"
                )

            if isinstance(node, ast.Name):
                if node.id not in ALLOWED_FIELDS:
                    raise FactorValidationError(
                        f"Disallowed identifier '{node.id}'. Allowed fields: {sorted(ALLOWED_FIELDS)}"
                    )
                fields_used.add(node.id)
                tokens.append(f"F:{node.id}")
                return node.id

            if isinstance(node, ast.Constant):
                if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                    raise FactorValidationError(
                        f"Disallowed literal type: {type(node.value).__name__}"
                    )
                val_str = f"{node.value:g}" if isinstance(node.value, float) else str(node.value)
                tokens.append(f"C:{val_str}")
                return val_str

            if isinstance(node, ast.UnaryOp):
                if isinstance(node.op, ast.USub):
                    if depth + 1 > self.max_ast_depth:
                        raise FactorValidationError(
                            f"AST depth exceeds max_ast_depth={self.max_ast_depth}"
                        )
                    tokens.append("OP:neg")
                    return f"neg({walk(node.operand, depth + 1)})"
                if isinstance(node.op, ast.UAdd):
                    return walk(node.operand, depth)
                raise FactorValidationError(f"Disallowed unary operator: {type(node.op).__name__}")

            if isinstance(node, ast.BinOp):
                if depth + 1 > self.max_ast_depth:
                    raise FactorValidationError(
                        f"AST depth exceeds max_ast_depth={self.max_ast_depth}"
                    )
                op_map = {
                    ast.Add: ("+", "ADD"),
                    ast.Sub: ("-", "SUB"),
                    ast.Mult: ("*", "MUL"),
                    ast.Div: ("/", "DIV"),
                }
                if type(node.op) not in op_map:
                    raise FactorValidationError(
                        f"Disallowed binary operator: {type(node.op).__name__}"
                    )
                sym, tok = op_map[type(node.op)]
                tokens.append(f"OP:{tok}")
                left = walk(node.left, depth + 1)
                right = walk(node.right, depth + 1)
                # Canonicalize commutative ops (+, *)
                if sym in ("+", "*") and right < left:
                    left, right = right, left
                return f"({left}{sym}{right})"

            if isinstance(node, ast.Call):
                if depth + 1 > self.max_ast_depth:
                    raise FactorValidationError(
                        f"AST depth exceeds max_ast_depth={self.max_ast_depth}"
                    )
                if node.keywords:
                    raise FactorValidationError("Keyword arguments are not allowed in DSL calls")
                if not isinstance(node.func, ast.Name):
                    raise FactorValidationError(
                        "Only direct operator calls are allowed (no attributes or lambdas)"
                    )
                op_name = node.func.id
                if op_name not in OPERATOR_REGISTRY:
                    raise FactorValidationError(f"Unknown/disallowed operator: '{op_name}'")
                spec = OPERATOR_REGISTRY[op_name]
                if len(node.args) not in spec.arity:
                    raise FactorValidationError(
                        f"Operator '{op_name}' expects arity {spec.arity}, got {len(node.args)}"
                    )
                ops_used.add(op_name)
                tokens.append(f"OP:{op_name}")
                rendered_args: list[str] = []
                for idx, arg in enumerate(node.args):
                    if idx in spec.window_arg_indices:
                        node_count += 1
                        if node_count > self.max_ast_nodes:
                            raise FactorValidationError(
                                f"AST node count exceeds max_ast_nodes={self.max_ast_nodes}"
                            )
                        w = _is_int_literal(arg)
                        if w < 2 or w > MAX_WINDOW:
                            raise FactorValidationError(
                                f"Window for '{op_name}' must be in [2, {MAX_WINDOW}], got {w}"
                            )
                        tokens.append(f"W:{w}")
                        rendered_args.append(str(w))
                    elif idx in spec.lag_arg_indices:
                        node_count += 1
                        if node_count > self.max_ast_nodes:
                            raise FactorValidationError(
                                f"AST node count exceeds max_ast_nodes={self.max_ast_nodes}"
                            )
                        d = _is_int_literal(arg)
                        if d < 1 or d > MAX_WINDOW:
                            raise FactorValidationError(
                                f"Lag for '{op_name}' must be in [1, {MAX_WINDOW}], got {d}"
                            )
                        tokens.append(f"L:{d}")
                        rendered_args.append(str(d))
                    elif idx in spec.scalar_arg_indices:
                        node_count += 1
                        if node_count > self.max_ast_nodes:
                            raise FactorValidationError(
                                f"AST node count exceeds max_ast_nodes={self.max_ast_nodes}"
                            )
                        v = _const_number(arg)
                        tokens.append(f"S:{v:g}")
                        rendered_args.append(f"{v:g}")
                    else:
                        rendered_args.append(walk(arg, depth + 1))
                if op_name in ("add", "mul") and len(rendered_args) == 2 and rendered_args[1] < rendered_args[0]:
                    rendered_args.reverse()
                return f"{op_name}({','.join(rendered_args)})"

            raise FactorValidationError(
                f"Disallowed AST construct: {type(node).__name__}"
            )

        canonical = walk(tree.body, 1)

        def max_depth(node: ast.AST) -> int:
            if isinstance(node, (ast.Name, ast.Constant)):
                return 0
            if isinstance(node, ast.UnaryOp):
                if isinstance(node.op, ast.UAdd):
                    return max_depth(node.operand)
                return 1 + max_depth(node.operand)
            if isinstance(node, ast.BinOp):
                return 1 + max(max_depth(node.left), max_depth(node.right))
            if isinstance(node, ast.Call):
                child_depths = [max_depth(a) for a in node.args]
                return 1 + (max(child_depths) if child_depths else 0)
            return 0

        d_val = max_depth(tree.body)
        if not fields_used:
            raise FactorValidationError("Factor expression must reference at least one data field")

        ast_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return ValidatedFactor(
            expression=expr.strip(),
            canonical_form=canonical,
            ast_hash=ast_hash,
            depth=d_val,
            node_count=node_count,
            fields_used=frozenset(fields_used),
            operators_used=frozenset(ops_used),
            tokens=tuple(tokens),
            tree=tree,
        )


def _eval_node(
    node: ast.AST,
    fields: dict[str, np.ndarray],
    pit_mask: np.ndarray,
    shape: tuple[int, int],
) -> Any:
    if isinstance(node, ast.Name):
        return fields[node.id]
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.UnaryOp):
        val = _eval_node(node.operand, fields, pit_mask, shape)
        if isinstance(node.op, ast.USub):
            return -val
        return val
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, fields, pit_mask, shape)
        right = _eval_node(node.right, fields, pit_mask, shape)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            with np.errstate(divide="ignore", invalid="ignore"):
                l_arr = np.broadcast_to(np.asarray(left, dtype=np.float64), shape)
                r_arr = np.broadcast_to(np.asarray(right, dtype=np.float64), shape)
                return np.where(np.isfinite(l_arr) & np.isfinite(r_arr) & (np.abs(r_arr) > 1e-12), l_arr / r_arr, 0.0)
        raise FactorValidationError(f"Unsupported binop: {type(node.op).__name__}")
    if isinstance(node, ast.Call):
        spec = OPERATOR_REGISTRY[node.func.id]  # type: ignore[union-attr]
        args: list[Any] = []
        for idx, arg in enumerate(node.args):
            if idx in spec.window_arg_indices or idx in spec.lag_arg_indices:
                args.append(_is_int_literal(arg))
            elif idx in spec.scalar_arg_indices:
                args.append(float(_const_number(arg)))
            else:
                val = _eval_node(arg, fields, pit_mask, shape)
                if np.ndim(val) == 0:
                    val = np.full(shape, float(val), dtype=np.float64)
                args.append(val)
        return call_operator(spec, args, pit_mask)
    raise FactorValidationError(f"Unsupported node at eval: {type(node).__name__}")


def compile_and_eval(
    expr: str,
    panel: PerpPanel,
    pit_mask: np.ndarray | None = None,
    max_ast_depth: int = 5,
    max_ast_nodes: int = 25,
) -> np.ndarray:
    """Validate and safely evaluate a causal factor expression on a PerpPanel (zero eval/exec)."""
    validator = FactorASTValidator(max_ast_depth=max_ast_depth, max_ast_nodes=max_ast_nodes)
    vf = validator.validate(expr)
    mask = pit_mask if pit_mask is not None else (panel.is_listed & np.isfinite(panel.close) & (panel.close > 0))
    fields = {name: panel.get_field(name) for name in vf.fields_used}
    raw = _eval_node(vf.tree.body, fields, mask, panel.shape)
    out = np.broadcast_to(np.asarray(raw, dtype=np.float64), panel.shape).copy()
    return np.where(mask & np.isfinite(out), out, np.nan)


def required_warmup_bars(expr: str, min_floor: int = 8) -> int:
    """Return the minimum number of closed bars needed to evaluate expr without truncation."""
    vf = FactorASTValidator().validate(expr)
    max_w = min_floor

    def walk(node: ast.AST) -> None:
        nonlocal max_w
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            spec = OPERATOR_REGISTRY.get(node.func.id)
            if spec is not None:
                for idx in (*spec.window_arg_indices, *spec.lag_arg_indices):
                    if idx < len(node.args):
                        val = _is_int_literal(node.args[idx])
                        if val > max_w:
                            max_w = val
            for arg in node.args:
                walk(arg)
        elif isinstance(node, ast.BinOp):
            walk(node.left)
            walk(node.right)
        elif isinstance(node, ast.UnaryOp):
            walk(node.operand)

    walk(vf.tree.body)
    return min(max_w, MAX_WINDOW)


def required_warmup_bars_for_sleeves(
    default_expr: str,
    sleeve_factors: dict[str, str] | None = None,
    min_floor: int = 8,
) -> int:
    """Return the maximum warmup bar requirement across the default expression and all sleeve factors."""
    exprs = [default_expr] + [e for e in (sleeve_factors or {}).values() if e]
    return max(required_warmup_bars(e, min_floor=min_floor) for e in exprs)
