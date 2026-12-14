"""Safe AST-based calculator tool (Layer 5) without dynamic eval/exec."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

from pydantic import BaseModel, Field

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
}


class CalculatorInput(BaseModel):
    """Input schema for safe arithmetic calculation."""

    expression: str = Field(..., min_length=1, max_length=200)


class CalculatorOutput(BaseModel):
    """Output schema for safe arithmetic calculation."""

    expression: str
    result: float


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int | float)
        and not isinstance(node.value, bool)
    ):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_node(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent exceeds safe bound (|exp| <= 100).")
        if isinstance(node.op, ast.Div | ast.FloorDiv | ast.Mod) and right == 0:
            raise ValueError("Division by zero is not permitted.")
        return float(_BINARY_OPS[type(node.op)](left, right))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _SAFE_FUNCS
    ):
        if node.keywords:
            raise ValueError("Keyword arguments are not supported in calculator expressions.")
        args = [_eval_node(arg) for arg in node.args]
        return float(_SAFE_FUNCS[node.func.id](*args))
    raise ValueError("Unsupported or unsafe expression syntax.")


def safe_calculate(payload: CalculatorInput) -> CalculatorOutput:
    """Evaluate a pure arithmetic expression using a restricted AST walker."""
    expr = payload.expression.strip()
    if len(expr) > 200:
        raise ValueError("Expression too long.")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError("Invalid arithmetic expression syntax.") from exc
    value = round(_eval_node(tree), 6)
    return CalculatorOutput(expression=expr, result=value)
