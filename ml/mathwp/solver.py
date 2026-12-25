"""Deterministic checks between the maths model's choice and the calculator.

The model only picks a template. Before anything is calculated, these checks
must pass; any failure declines with a reason, so a misreading becomes an
honest refusal rather than a verified wrong answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from backend.agent.text_rules import NUMBER_PATTERN, RATE_QUESTION, asks_for_a_total, normalize
from ml.mathwp.expression import evaluate, fill, placeholders, text_numbers
from ml.mathwp.model import OTHER

# Chosen on the dev split only (test sets untouched): at 0.9 the fine-tuned model answered
# 45.6% of dev problems with no wrong answer; at 0.6, 0.9% were wrong.
DEFAULT_MIN_CONFIDENCE = 0.9
_COUNT_QUESTION = re.compile(r"\bhow\s+many\b")
_AMOUNT_QUESTION = re.compile(r"\bhow\s+(?:many|much)\b")
_MARKED_PERCENT = re.compile(r"\d\s*(?:%|per\s?cent\b)")
_SINGLE_DIVISION = re.compile(r"^n(\d+) / n(\d+)$")
_NUMBER_OR_WORD = re.compile(rf"{NUMBER_PATTERN}%?|[a-z]+")
_DISTANCE = {"km", "kilometre", "kilometer", "mile", "metre", "meter", "m"}
_TIME = {"hour", "hr", "minute", "min", "second", "sec"}
_FILLER = {"more", "of", "a", "an", "the", "in", "each", "every", "per"}


def _singular(word: str) -> str:
    return word[:-1] if word.endswith("s") and len(word) > 3 else word


def number_units(lowered: str) -> Dict[int, str]:
    """The unit word after each number, by placeholder index: "1792 km in 32 hours" -> {1: "km", 2: "hour"}."""
    tokens = _NUMBER_OR_WORD.findall(lowered)
    units: Dict[int, str] = {}
    index = 0
    for position, token in enumerate(tokens):
        if re.fullmatch(rf"{NUMBER_PATTERN}%?", token):
            index += 1
            follower = next((t for t in tokens[position + 1 : position + 3] if t.isalpha() and t not in _FILLER), None)
            if follower:
                units[index] = _singular(follower)
    return units


def unit_mismatch(lowered: str, template: str) -> Optional[str]:
    """For a rate question answered by one division, the units must divide the right way round.

    Found on new phrasings: "In 32 hours a van travels 1792 km. What is its speed?" was
    answered 32 / 1792 at 95% confidence; the model had learned the order, not the units.
    """
    match = _SINGLE_DIVISION.match(template)
    if not match:
        return None
    units = number_units(lowered)
    top, bottom = units.get(int(match.group(1)), ""), units.get(int(match.group(2)), "")
    asks_speed = re.search(r"\bspeed\b|\bper\s+hour\b|\ban\s+hour\b|\bkm\s*/\s*h\b", lowered)
    if asks_speed and (top in _TIME or bottom in _DISTANCE):
        return f"A speed is distance over time, but {template} divides {top or '?'} by {bottom or '?'}."
    per = re.search(r"\bper\s+([a-z]+)", lowered)
    if per:
        rate_unit = _singular(per.group(1))
        if rate_unit in units.values() and (top == rate_unit or bottom != rate_unit):
            return (
                f"The question asks for a rate per {rate_unit}, but {template} divides {top or '?'} by {bottom or '?'}."
            )
    return None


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
    mismatch = unit_mismatch(lowered, template)
    if mismatch:
        return decline(mismatch)
    if "/ 100" in template and not _MARKED_PERCENT.search(lowered):
        return decline(f"{template} reads a number as a percentage, but none is marked as one.")
    if len(numbers) == 2 and "/" not in template and re.search(RATE_QUESTION, lowered):
        return decline(f"The question asks for an amount for one, which {template} does not give.")
    if _SINGLE_DIVISION.match(template) and asks_for_a_total(lowered):
        return decline(f"The question asks for a total, which {template} does not give.")
    value = evaluate(template, numbers)
    if value is None:
        return decline(f"{template} cannot be evaluated on these numbers.")
    if _AMOUNT_QUESTION.search(lowered) and value < 0:
        return decline(f"A 'how many/much' answer cannot be negative ({value:g}); the numbers were combined wrongly.")
    if _COUNT_QUESTION.search(lowered) and value < 1:
        return decline(f"A 'how many' answer cannot be {value:g}; the numbers were combined wrongly.")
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
