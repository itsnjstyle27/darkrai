"""Deterministic grounding checks for what an LLM produces.

Measuring a local 7B model on hand-written set 3 found three ways an LLM turns
into a confident wrong answer that still looks verified:

* **Plans that drop data.** "Riya scored 78 and Arjun scored 93" was planned as
  "Calculate the difference between Arjun's score and Riya's score": the
  numbers were gone, so no later step could be right.
* **Inputs with invented numbers.** "Book a cab to the airport at 6 am" became
  the calculator expression 6 * 3600, which "succeeded".
* **Answers not backed by evidence.** The answer said "15 more marks" while the
  only verified output was 0.

Each check is a small, explicit rule over numbers, the one kind of content an
agent must never make up. A failed check rejects the LLM output; the caller
falls back to the deterministic path (rule planner, no input, template answer).
"""

from __future__ import annotations

import ast
import math
import re
from typing import Any, Iterable, List, Optional, Set

from backend.agent.text_rules import NUMBER_PATTERN, normalize

# Numbers a generated input may use without them appearing in the task:
# identities, doubling/halving, and percent scaling.
ALLOWED_CONSTANTS = {0.0, 1.0, 2.0, 100.0}
_CITATION = re.compile(r"\[T\d+\]")


def numbers_in(text: str) -> List[float]:
    return [float(n) for n in re.findall(NUMBER_PATTERN, normalize(str(text)))]


def _close(value: float, pool: Iterable[float]) -> bool:
    # Answers round ("1,790,166.67" for 1790166.6667) and outputs may print more digits.
    return any(math.isclose(value, other, rel_tol=1e-3, abs_tol=1e-6) or abs(value - other) < 0.01 for other in pool)


def plan_drops_numbers(goal: str, task_descriptions: List[str]) -> Optional[str]:
    """A reason when numbers stated in the goal appear in no planned task."""
    planned = set(numbers_in(" ".join(task_descriptions)))
    missing = sorted({n for n in numbers_in(goal) if n not in planned})
    if missing:
        listed = ", ".join(f"{n:g}" for n in missing)
        return f"The plan dropped number(s) {listed} stated in the goal."
    return None


def _code_numbers(code: str) -> List[float]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return numbers_in(code)
    return [
        float(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    ]


def invented_numbers(tool_id: str, args: Any, sources: List[str], upstream: List[float]) -> List[float]:
    """Numbers in an LLM-generated tool input that the task, goal, and upstream results never mention."""
    if tool_id == "calculator":
        used = numbers_in(str((args or {}).get("expression", "")))
    elif tool_id == "python":
        used = _code_numbers(str((args or {}).get("code", "")))
    else:
        return []
    allowed: Set[float] = set(ALLOWED_CONSTANTS) | set(upstream)
    for source in sources:
        allowed |= set(numbers_in(source))
    return sorted({n for n in used if not _close(n, allowed)})


def ungrounded_answer_numbers(answer: str, evidence: List[str], goal: str) -> List[float]:
    """Numbers an answer states that no verified output (or the goal) contains."""
    pool = set(numbers_in(goal)) | set(ALLOWED_CONSTANTS)
    for text in evidence:
        pool |= set(numbers_in(text))
    stated = numbers_in(_CITATION.sub(" ", answer))
    return sorted({n for n in stated if not _close(n, pool)})
