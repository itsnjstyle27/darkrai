"""Schema-validated JSON generation with a bounded repair loop.

Providers that support structured outputs already constrain the response to
the schema; this layer still parses and validates every reply (local models
and older checkpoints are not always constrained), feeds concrete validation
errors back for a bounded number of repair rounds, and records each call's
usage so the runtime can report tokens and latency per run.
"""

from __future__ import annotations

import json
import re
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from backend.llm.provider import LLMError, LLMProvider
from backend.tools.schema_validation import validate_json_schema

Validator = Callable[[Any], Optional[str]]


@dataclass
class LLMCallRecord:
    purpose: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    ok: bool
    error: Optional[str] = None


@dataclass
class UsageMeter:
    """Collects every LLM call made on behalf of one run."""

    calls: List[LLMCallRecord] = field(default_factory=list)

    def record(self, call: LLMCallRecord) -> None:
        self.calls.append(call)

    def totals(self) -> Dict[str, Any]:
        return {
            "calls": len(self.calls),
            "input_tokens": sum(call.input_tokens for call in self.calls),
            "output_tokens": sum(call.output_tokens for call in self.calls),
            "latency_ms": round(sum(call.latency_ms for call in self.calls), 1),
            "failures": sum(not call.ok for call in self.calls),
        }


# The runtime sets a meter per run; worker threads inherit it through the context copy
# made by asyncio.to_thread, so concurrent sessions never mix their usage.
CURRENT_METER: ContextVar[Optional[UsageMeter]] = ContextVar("darkrai_llm_meter", default=None)


def parse_json_text(text: str) -> Any:
    """Parse a JSON reply, tolerating code fences or a short preamble from local models."""
    stripped = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", stripped, re.DOTALL)
    if fenced:
        stripped = fenced.group(1)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for index, character in enumerate(stripped):
            if character in "{[":
                try:
                    value, _ = decoder.raw_decode(stripped, index)
                    return value
                except json.JSONDecodeError:
                    continue
        raise


def complete_json(
    provider: LLMProvider,
    *,
    purpose: str,
    system: str,
    prompt: str,
    schema: Dict[str, Any],
    validate: Optional[Validator] = None,
    effort: str = "medium",
    max_rounds: int = 2,
    meter: Optional[UsageMeter] = None,
) -> Any:
    """Return JSON that satisfies ``schema`` and ``validate``, or raise ``LLMError``."""
    meter = meter or CURRENT_METER.get()
    feedback: List[str] = []
    for _ in range(max_rounds):
        request = prompt
        if feedback:
            request += (
                "\n\nYour previous reply was rejected for this reason:\n"
                f"{feedback[-1]}\nReturn a corrected JSON object only."
            )
        try:
            result = provider.complete(system=system, prompt=request, json_schema=schema, effort=effort)
        except LLMError as exc:
            if meter:
                meter.record(LLMCallRecord(purpose, provider.name, provider.model, 0, 0, 0.0, False, str(exc)))
            raise
        problem: Optional[str] = None
        data: Any = None
        try:
            data = parse_json_text(result.text)
        except json.JSONDecodeError as exc:
            problem = f"Reply was not valid JSON ({exc.msg})."
        if problem is None:
            errors = validate_json_schema(data, schema)
            if errors:
                problem = "Schema violations: " + "; ".join(errors[:5])
        if problem is None and validate is not None:
            problem = validate(data)
        if meter:
            meter.record(
                LLMCallRecord(
                    purpose,
                    result.provider,
                    result.model,
                    result.input_tokens,
                    result.output_tokens,
                    result.latency_ms,
                    problem is None,
                    problem,
                )
            )
        if problem is None:
            return data
        feedback.append(problem)
    raise LLMError(f"{purpose}: no valid reply after {max_rounds} rounds ({feedback[-1]})")


def complete_text(
    provider: LLMProvider,
    *,
    purpose: str,
    system: str,
    prompt: str,
    effort: str = "low",
    meter: Optional[UsageMeter] = None,
) -> str:
    meter = meter or CURRENT_METER.get()
    try:
        result = provider.complete(system=system, prompt=prompt, effort=effort)
    except LLMError as exc:
        if meter:
            meter.record(LLMCallRecord(purpose, provider.name, provider.model, 0, 0, 0.0, False, str(exc)))
        raise
    if meter:
        meter.record(
            LLMCallRecord(
                purpose,
                result.provider,
                result.model,
                result.input_tokens,
                result.output_tokens,
                result.latency_ms,
                True,
            )
        )
    return result.text.strip()
