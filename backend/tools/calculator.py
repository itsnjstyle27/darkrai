import ast
import math
import operator
import time
from typing import Any, Callable, Dict

from backend.tools.base import BaseTool, ToolResult


class CalculatorError(ValueError):
    pass


_BINARY_OPS: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
}
_UNARY_OPS: Dict[type, Callable[[Any], Any]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
MAX_EXPONENT = 1_000
MAX_MAGNITUDE = 1e100


def safe_arithmetic_eval(expression: str) -> float:
    """Evaluate +, -, *, /, //, ** over numeric literals without ``eval``.

    The tool runs inside the API process, so exponent and magnitude caps keep
    inputs such as ``9**9**9`` from pinning a CPU core indefinitely.
    """
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise CalculatorError(f"invalid syntax: {exc.msg}") from exc

    def visit(node: ast.AST):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](visit(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and (
                abs(right) > MAX_EXPONENT or (abs(left) > 1 and abs(right) * math.log10(abs(left)) > 100)
            ):
                raise CalculatorError("exponent is too large")
            if isinstance(node.op, (ast.Div, ast.FloorDiv)) and right == 0:
                raise CalculatorError("division by zero")
            value = _BINARY_OPS[type(node.op)](left, right)
            if isinstance(value, complex):
                raise CalculatorError("result is not a real number")
            if abs(value) > MAX_MAGNITUDE:
                raise CalculatorError("result magnitude exceeds 1e100")
            return value
        raise CalculatorError(f"unsupported syntax: {type(node).__name__}")

    result = visit(tree)
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return result


class CalculatorTool(BaseTool):
    @property
    def tool_id(self) -> str:
        return "calculator"

    @property
    def name(self) -> str:
        return "Basic Calculator"

    @property
    def description(self) -> str:
        return "Evaluates basic arithmetic expressions deterministically."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string", "minLength": 1, "maxLength": 400,
                    "description": "Mathematical expression (e.g., '10 + 2 * 5')",
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        }

    @property
    def output_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "result": {"type": "number"}
            },
            "required": ["result"],
            "additionalProperties": False,
        }

    def validate_input(self, **kwargs) -> bool:
        if "expression" not in kwargs:
            return False
        # Simple sandbox check: only digits, basic operators, and spaces
        expr = kwargs["expression"]
        allowed = set("0123456789+-*/(). ")
        return all(c in allowed for c in expr)

    def execute(self, **kwargs) -> ToolResult:
        start_time = time.time()

        if not self.validate_input(**kwargs):
            return ToolResult(
                status="error",
                output=None,
                error="invalid_input: expression contains invalid or unsafe characters",
                execution_time=time.time() - start_time
            )

        try:
            result = safe_arithmetic_eval(kwargs["expression"])
            return ToolResult(
                status="success",
                output={"result": result},
                execution_time=time.time() - start_time
            )
        except Exception as e:
            return ToolResult(
                status="error",
                output=None,
                error=str(e),
                execution_time=time.time() - start_time
            )
