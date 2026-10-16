"""Deterministic checks between the maths model's choice and the calculator.

The model only picks a template. Before anything is calculated, these checks
must pass; any failure declines with a reason, so a misreading becomes an
honest refusal rather than a verified wrong answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from backend.agent.text_rules import normalize
from ml.mathwp.expression import evaluate, fill, placeholders, text_numbers
from ml.mathwp.model import OTHER

# Chosen on the dev split only (test sets untouched): at 0.9 the fine-tuned model answered
# 45.6% of dev problems with no wrong answer; at 0.6, 0.9% were wrong.
DEFAULT_MIN_CONFIDENCE = 0.9
_COUNT_QUESTION = re.compile(r"\bhow\s+many\b")
_AMOUNT_QUESTION = re.compile(r"\bhow\s+(?:many|much)\b")


@dataclass
class Solution:
    expression: Optional[str]
    value: Optional[float]
    reason: str
    template: str
    confidence: float


def solve(
    text: str,
    template: str,
    confidence: float,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    whole_counts: bool = False,
) -> Solution:
    """The concrete expression for ``text`` under ``template``, or a reason to decline."""
    from backend.agent.executor.argument_builder import UNEXPRESSED_OPERATION

    def decline(reason: str) -> Solution:
        return Solution(None, None, reason, template, confidence)

    if template == OTHER:
        return decline("The maths model does not recognise this problem's structure.")
    if confidence < min_confidence:
        return decline(f"The maths model is not confident ({confidence:.0%} for {template}).")
    numbers = text_numbers(text)
    needed = placeholders(template)
    if needed and needed[-1] > len(numbers):
        return decline(f"The template {template} needs more numbers than the problem states.")
    unused = [f"n{i}" for i in range(1, len(numbers) + 1) if i not in needed]
    if unused:
        # Darkrai's rule everywhere: account for every number, or decline.
        return decline(f"The template {template} leaves {', '.join(unused)} unused.")
    lowered = normalize(text)
    unexpressed = UNEXPRESSED_OPERATION.search(lowered)
    if unexpressed and "%" not in template:
        return decline(f"The problem asks for '{unexpressed.group(0)}', which {template} does not compute.")
    value = evaluate(template, numbers)
    if value is None:
        return decline(f"{template} cannot be evaluated on these numbers.")
    if _AMOUNT_QUESTION.search(lowered) and value < 0:
        return decline(f"A 'how many/much' answer cannot be negative ({value:g}); the numbers were combined wrongly.")
    if whole_counts and _COUNT_QUESTION.search(lowered) and abs(value - round(value)) > 1e-9:
        return decline(f"A 'how many' answer should be a whole number, not {value:g}.")
    expression = fill(template, numbers)
    return Solution(expression, value, f"maths model: {template} ({confidence:.0%})", template, confidence)


def outcomes(
    texts: Sequence[str],
    answers: Sequence[float],
    predictions: Sequence[Tuple[str, float]],
    min_confidence: float,
    whole_counts: bool = False,
) -> List[str]:
    """Per problem: "correct", "wrong" (answered, not the gold answer), or "declined"."""
    result = []
    for text, answer, (template, confidence) in zip(texts, answers, predictions, strict=True):
        solution = solve(text, template, confidence, min_confidence, whole_counts)
        if solution.value is None:
            result.append("declined")
        elif abs(solution.value - answer) <= 1e-4 * max(1.0, abs(answer)):
            result.append("correct")
        else:
            result.append("wrong")
    return result
