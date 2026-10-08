"""LLM goal parser: natural-language goal → structured goal, with rule-based fallback."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from backend.llm.provider import LLMError, LLMProvider
from backend.llm.structured import UsageMeter, complete_json

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """Extract a structured representation of the user's goal for an agent runtime.
objective: one sentence restating what must be achieved.
entities: the concrete things, datasets, documents, or values the goal mentions.
constraints: explicit limits or requirements (budgets, thresholds, counts, formats), each as name and value.
required_output: the form of the final answer (e.g. "a number", "a ranked list", "a short report").
Only include information stated in the goal."""

SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "objective": {"type": "string"},
        "entities": {"type": "array", "items": {"type": "string"}},
        "constraints": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "value": {"type": "string"}},
                "required": ["name", "value"],
                "additionalProperties": False,
            },
        },
        "required_output": {"type": "string"},
    },
    "required": ["objective", "entities", "constraints", "required_output"],
    "additionalProperties": False,
}


class LLMGoalParser:
    source = "llm"

    def __init__(self, llm: LLMProvider, fallback: Any):
        self.llm = llm
        self.fallback = fallback
        self.model_name = f"{llm.name}:{llm.model}"
        self.meter: Optional[UsageMeter] = None
        self.last_recovered_fields: List[str] = []

    def parse_goal(self, text: str) -> Dict[str, Any]:
        try:
            data = complete_json(
                self.llm,
                purpose="goal",
                system=SYSTEM_PROMPT,
                prompt=f"Goal: {text}",
                schema=SCHEMA,
                effort="low",
                meter=self.meter,
            )
        except LLMError as exc:
            logger.warning("LLM goal parser failed, using rule-based parser: %s", exc)
            self.source = "llm_fallback"
            return self.fallback.parse_goal(text)
        self.source = "llm"
        self.last_recovered_fields = ["objective", "entities", "constraints", "required_output"]
        return {
            "objective": data["objective"].strip() or text,
            "entities": [entity for entity in data["entities"] if entity.strip()],
            "constraints": {item["name"]: item["value"] for item in data["constraints"] if item["name"].strip()},
            "required_output": data["required_output"].strip() or "text summary",
        }
