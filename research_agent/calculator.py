"""A safe arithmetic evaluator built on the ``ast`` module.

Only numbers, a small set of operators, two constants and a handful of
math functions are allowed. Anything else (names, attributes, imports,
subscripts, comprehensions, ...) is rejected, so model-supplied text can
never turn into arbitrary code execution. ``eval`` is never used.
"""

from __future__ import annotations

import ast
import math
import operator

from langchain_core.tools import tool


class CalculatorError(ValueError):
    """Raised when an expression is invalid or not allowed."""


_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}

_FUNCTIONS = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "min": min,
    "max": max,
}

_MAX_EXPONENT = 1000
_MAX_ABS_RESULT = 1e308


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalculatorError("Only plain numbers are allowed.")
        return node.value
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise CalculatorError(f"Unknown name: {node.id!r}. Only pi, e and tau are allowed.")
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise CalculatorError("Exponent is too large.")
        try:
            result = _BINARY_OPS[type(node.op)](left, right)
        except ZeroDivisionError:
            raise CalculatorError("Division by zero.") from None
        except OverflowError:
            raise CalculatorError("Result is too large.") from None
        if isinstance(result, complex) or abs(result) > _MAX_ABS_RESULT:
            raise CalculatorError("Result is out of range.")
        return result
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            raise CalculatorError(
                "Only these functions are allowed: " + ", ".join(sorted(_FUNCTIONS))
            )
        if node.keywords:
            raise CalculatorError("Keyword arguments are not allowed.")
        args = [_evaluate(arg) for arg in node.args]
        try:
            return _FUNCTIONS[node.func.id](*args)
        except (ValueError, TypeError, OverflowError) as exc:
            raise CalculatorError(f"Bad call to {node.func.id}: {exc}") from None
    raise CalculatorError(f"Not allowed in a calculation: {type(node).__name__}.")


def calculate(expression: str) -> float:
    """Evaluate an arithmetic expression safely and return a float/int."""
    text = (expression or "").strip()
    if not text:
        raise CalculatorError("Empty expression.")
    if len(text) > 500:
        raise CalculatorError("Expression is too long.")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        raise CalculatorError(f"Could not parse expression: {text!r}") from None
    return _evaluate(tree)


def format_number(value: float) -> str:
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.10g}"


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression, e.g. '18/100*2450' or 'sqrt(144)+2**3'.

    Supports + - * / // % **, parentheses, pi/e/tau and functions such as
    sqrt, log10, sin, cos, abs, round, floor, ceil, min and max.
    """
    try:
        result = calculate(expression)
    except CalculatorError as exc:
        return f"Calculator error: {exc}"
    return f"{expression.strip()} = {format_number(result)}"
