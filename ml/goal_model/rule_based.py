"""Deterministic goal parser used when no fine-tuned goal checkpoint is configured."""

import re
from typing import Any, Dict, List

from backend.agent.text_rules import NUMBER_PATTERN, longest_number_list, normalize


class RuleBasedGoalParser:
    model_name = "rule_based_goal_parser"
    source = "rule_based"

    def __init__(self):
        self.last_output_valid = None
        self.last_output_schema_valid = None
        self.last_output_repaired = False
        self.last_output_postprocessed = False
        self.last_recovered_fields: List[str] = []
        self.last_raw_output = ""

    def parse_goal(self, text: str) -> Dict[str, Any]:
        s = normalize(text)
        constraints: Dict[str, Any] = {}
        bound = re.search(rf"\b(?:under|below|less\s+than|at\s+most|within|max(?:imum)?)\s+({NUMBER_PATTERN})", s)
        if bound:
            constraints["max_value"] = float(bound.group(1))
        floor = re.search(rf"\b(?:above|over|more\s+than|at\s+least|min(?:imum)?)\s+({NUMBER_PATTERN})", s)
        if floor:
            constraints["min_value"] = float(floor.group(1))
        top_k = re.search(r"\b(?:top|first|bottom|last)\s+(\d+)\b", s)
        if top_k:
            constraints["top_k"] = int(top_k.group(1))

        values = longest_number_list(text)
        entities = [f"{len(values)} numeric values"] if values else []
        entities += sorted(set(re.findall(r"\b(fibonacci|primes?|median|mean|average|laptops?|prices?)\b", s)))

        if values or re.search(r"\b(sort|top|list|filter|which|primes?|unique)\b", s):
            required_output = "computed list or statistic"
        elif re.search(r"\d", s):
            required_output = "numeric result"
        else:
            required_output = "text summary"
        self.last_recovered_fields = sorted(
            key
            for key, value in {
                "constraints": constraints,
                "entities": entities,
            }.items()
            if value
        )
        return {
            "objective": text.strip(),
            "entities": entities,
            "constraints": constraints,
            "required_output": required_output,
        }
