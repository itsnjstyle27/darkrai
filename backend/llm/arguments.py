"""LLM tool-argument and code generation, including error-driven code repair."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from backend.llm.guardrails import UNTRUSTED_DATA_RULE, wrap_untrusted
from backend.llm.provider import LLMProvider
from backend.llm.schemas import structured_output_schema
from backend.llm.structured import UsageMeter, complete_json

PYTHON_SANDBOX_RULES = """The Python tool runs code in a restricted sandbox:
- Allowed imports only: math, json, random, re, datetime, collections, itertools, functools, statistics, string, decimal.
- No files, network, subprocesses, eval/exec, or attributes starting with an underscore.
- Use print() for the final answer; only stdout is returned. Print just the answer value(s), clearly.
- load_dataset(name) returns a list of dict rows for an uploaded CSV dataset (numeric cells are already int/float).
- Keep the code short, deterministic, and under 3 seconds of CPU."""

SYSTEM_PROMPT = f"""You generate the input arguments for one tool call in the Darkrai agent runtime.
Return only the JSON arguments for the named tool, matching its schema exactly.
Use the task description and any upstream results; do not invent data that is not provided.
{UNTRUSTED_DATA_RULE}

{PYTHON_SANDBOX_RULES}"""


def _context_block(upstream_outputs: List[Any], datasets: Dict[str, List[str]]) -> str:
    parts = []
    if datasets:
        listing = "\n".join(f"- {name}: columns {', '.join(columns)}" for name, columns in datasets.items())
        parts.append(f"Uploaded datasets (use load_dataset(name) in Python):\n{listing}")
    for index, output in enumerate(upstream_outputs, start=1):
        parts.append(wrap_untrusted(f"upstream_result_{index}", output))
    return "\n\n".join(parts)


class LLMArgumentGenerator:
    def __init__(self, llm: LLMProvider):
        self.llm = llm
        self.meter: Optional[UsageMeter] = None

    def generate(
        self,
        tool: Dict[str, Any],
        description: str,
        upstream_outputs: Optional[List[Any]] = None,
        datasets: Optional[Dict[str, List[str]]] = None,
    ) -> Dict[str, Any]:
        """Return arguments for ``tool`` (a registry entry); raises ``LLMError`` on failure."""
        prompt = (
            f"Tool: {tool['tool_id']} — {tool['description']}\n"
            f"Task: {description}\n\n{_context_block(upstream_outputs or [], datasets or {})}"
        ).strip()
        return complete_json(
            self.llm,
            purpose=f"arguments:{tool['tool_id']}",
            system=SYSTEM_PROMPT,
            prompt=prompt,
            schema=structured_output_schema(tool["input_schema"]),
            effort="medium" if tool["tool_id"] == "python" else "low",
            meter=self.meter,
        )

    def repair(
        self,
        tool: Dict[str, Any],
        description: str,
        previous_args: Dict[str, Any],
        error: str,
        upstream_outputs: Optional[List[Any]] = None,
        datasets: Optional[Dict[str, List[str]]] = None,
    ) -> Dict[str, Any]:
        """Regenerate arguments after a failed execution, given the concrete error."""
        prompt = (
            f"Tool: {tool['tool_id']} — {tool['description']}\n"
            f"Task: {description}\n\n"
            f"The previous arguments failed.\nPrevious arguments:\n{wrap_untrusted('previous_arguments', previous_args)}\n"
            f"Error:\n{wrap_untrusted('tool_error', error, limit=2000)}\n\n"
            f"Fix the problem and return corrected arguments.\n\n"
            f"{_context_block(upstream_outputs or [], datasets or {})}"
        ).strip()
        return complete_json(
            self.llm,
            purpose=f"repair:{tool['tool_id']}",
            system=SYSTEM_PROMPT,
            prompt=prompt,
            schema=structured_output_schema(tool["input_schema"]),
            effort="medium",
            meter=self.meter,
        )
