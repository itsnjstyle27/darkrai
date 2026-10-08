import ast
import json
import logging
import os
import re
from decimal import Decimal, InvalidOperation
from json import JSONDecodeError
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from ml.goal_model.prompt import add_goal_json_tokens, build_goal_prompt

logger = logging.getLogger(__name__)


class GoalUnderstandingModel:
    """
    NLP Model responsible for converting natural language goals into structured
    representations. Utilizes a Seq2Seq transformer (e.g., FLAN-T5) as a base,
    designed to be fine-tuned on the Darkrai goal-understanding dataset.
    """

    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        model_name = model_name or os.getenv("DARKRAI_GOAL_MODEL_PATH") or "google/flan-t5-small"
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading GoalUnderstandingModel ({model_name}) on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        add_goal_json_tokens(self.tokenizer, self.model)
        self.last_output_valid = False
        self.last_output_schema_valid = False
        self.last_output_repaired = False
        self.last_output_postprocessed = False
        self.last_recovered_fields: List[str] = []
        self.last_raw_output = ""
        self.source = "model"

    def generate_prompt(self, text: str) -> str:
        return build_goal_prompt(text)

    def parse_goal(self, text: str) -> Dict[str, Any]:
        """
        Parses a natural language goal into a structured dict.
        Returns a dict with keys: objective, entities, constraints, required_output.
        The AgentRuntime constructs the Goal object from this dict.
        """
        prompt = self.generate_prompt(text)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        self.last_output_valid = False
        self.last_output_schema_valid = False
        self.last_output_repaired = False
        self.last_output_postprocessed = False
        self.last_recovered_fields = []

        # Generate structured output (temperature removed — use do_sample=False for greedy)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=160,
                do_sample=False,
                num_beams=4,
                no_repeat_ngram_size=3,
                repetition_penalty=1.1,
            )

        decoded = str(self.tokenizer.decode(outputs[0], skip_special_tokens=True))
        self.last_raw_output = decoded.strip()
        self.last_output_valid = self._is_strict_json_object(decoded)

        try:
            parsed_data = self._decode_json_object(decoded)
            if not isinstance(parsed_data, dict):
                raise ValueError(f"Expected JSON object, got {type(parsed_data).__name__}")
            if not isinstance(parsed_data.get("objective"), str) or not parsed_data["objective"].strip():
                raise ValueError("objective must be a non-empty string")
            if not isinstance(parsed_data.get("entities"), list) or not all(
                isinstance(entity, str) for entity in parsed_data["entities"]
            ):
                raise ValueError("entities must be a list of strings")
            if not isinstance(parsed_data.get("constraints"), dict):
                raise ValueError("constraints must be an object")
            if not isinstance(parsed_data.get("required_output"), str) or not parsed_data["required_output"].strip():
                raise ValueError("required_output must be a non-empty string")
            self.last_output_schema_valid = True
            self.last_raw_output = decoded.strip()
            normalized, accepted = self._ground_fields(parsed_data, text)
            self.last_recovered_fields = sorted(accepted)
            self.last_output_postprocessed = normalized != parsed_data
            return normalized
        except (json.JSONDecodeError, ValueError) as e:
            recovered = self._ground_fields(self._recover_fields(decoded), text)[1]
            if recovered:
                self.last_output_repaired = True
                self.last_output_postprocessed = True
                self.last_recovered_fields = sorted(recovered)
                logger.info("Recovered goal fields %s from malformed model output", self.last_recovered_fields)
                return self._ground_fields(recovered, text)[0]
            self.last_output_postprocessed = True
            logger.warning("GoalModel fallback triggered. Output: %r. Reason: %s", decoded[:400], e)
            return {
                "objective": text,
                "entities": [],
                "constraints": {},
                "required_output": "text summary",
            }

    @staticmethod
    def _is_strict_json_object(decoded: str) -> bool:
        """Report whether the model emitted one complete JSON object without repair."""
        try:
            return isinstance(json.loads(decoded.strip()), dict)
        except (json.JSONDecodeError, TypeError):
            return False

    @staticmethod
    def _recover_fields(decoded: str) -> Dict[str, Any]:
        """Recover individually valid JSON fields without trusting malformed neighbors."""
        recovered: Dict[str, Any] = {}
        decoder = json.JSONDecoder()
        expected_types = {
            "objective": str,
            "entities": list,
            "constraints": dict,
            "required_output": str,
        }
        for field, expected_type in expected_types.items():
            match = re.search(rf"""(?:\"{field}\"|'{field}'|\b{field}\b)\s*:\s*""", decoded)
            if not match:
                continue
            start = match.end()
            while start < len(decoded) and decoded[start].isspace():
                start += 1
            try:
                value, _ = decoder.raw_decode(decoded, start)
            except json.JSONDecodeError:
                if expected_type is not str or start >= len(decoded) or decoded[start] != "'":
                    continue
                single_quoted = re.match(r"'(?:\\.|[^'\\])*'", decoded[start:])
                if not single_quoted:
                    continue
                try:
                    value = ast.literal_eval(single_quoted.group(0))
                except (SyntaxError, ValueError):
                    continue
            if isinstance(value, expected_type):
                if expected_type is str and not value.strip():
                    continue
                if field == "entities" and not all(isinstance(entity, str) for entity in value):
                    continue
                recovered[field] = value
        return recovered

    @staticmethod
    def _ground_fields(fields: Dict[str, Any], source_text: str):
        """Keep model fields anchored to the user request; fall back per field otherwise."""
        stop_words = {
            "a",
            "an",
            "the",
            "of",
            "to",
            "from",
            "for",
            "in",
            "on",
            "and",
            "with",
            "by",
            "as",
            "can",
            "could",
            "please",
            "help",
            "me",
            "my",
            "i",
            "want",
            "need",
            "you",
            "user",
            "calculate",
            "compute",
            "find",
            "identify",
            "list",
            "extract",
            "parse",
            "analyze",
            "score",
            "monitor",
            "generate",
            "group",
            "return",
            "show",
            "provide",
            "determine",
            "what",
            "which",
        }

        def tokens(value: Any):
            words = re.findall(r"[a-z0-9]+", str(value).lower())
            normalized = []
            for word in words:
                if word.endswith("ies") and len(word) > 4:
                    word = word[:-3] + "y"
                elif word.endswith("ees") and len(word) > 4:
                    word = word[:-1]
                elif word.endswith("es") and len(word) > 4:
                    word = word[:-2]
                elif word.endswith("s") and len(word) > 3:
                    word = word[:-1]
                if word and word not in stop_words:
                    normalized.append(word)
            return normalized

        source_tokens = set(tokens(source_text))

        def grounded(value: Any, threshold: float) -> bool:
            value_tokens = tokens(value)
            return bool(value_tokens) and len(set(value_tokens) & source_tokens) / len(set(value_tokens)) >= threshold

        def canonical_number(value: Any):
            try:
                return Decimal(str(value).replace(",", "")).normalize()
            except (InvalidOperation, ValueError):
                return None

        result: Dict[str, Any] = {
            "objective": source_text,
            "entities": [],
            "constraints": {},
            "required_output": "text summary",
        }
        accepted: Dict[str, Any] = {}
        objective = fields.get("objective")
        if isinstance(objective, str) and objective.strip() and grounded(objective, 0.6):
            result["objective"] = objective.strip()
            accepted["objective"] = result["objective"]

        entities = fields.get("entities")
        if isinstance(entities, list):
            grounded_entities = list(
                dict.fromkeys(
                    entity.strip()
                    for entity in entities
                    if isinstance(entity, str) and entity.strip() and grounded(entity, 0.5)
                )
            )
            if grounded_entities:
                result["entities"] = grounded_entities
                accepted["entities"] = grounded_entities

        constraints = fields.get("constraints")
        if isinstance(constraints, dict):
            grounded_constraints = {}
            source_numeric = {
                number
                for token in re.findall(r"\d+(?:\.\d+)?", source_text.replace(",", ""))
                if (number := canonical_number(token)) is not None
            }

            def grounded_constraint_value(value: Any) -> bool:
                if isinstance(value, bool):
                    return False
                if isinstance(value, (int, float)):
                    return canonical_number(value) in source_numeric
                if isinstance(value, str):
                    return grounded(value, 0.75)
                if isinstance(value, list):
                    return bool(value) and all(grounded_constraint_value(item) for item in value)
                return False

            for key, value in constraints.items():
                if not grounded(key, 0.75):
                    continue
                if not grounded_constraint_value(value):
                    continue
                grounded_constraints[key] = value
            if grounded_constraints:
                result["constraints"] = grounded_constraints
                accepted["constraints"] = grounded_constraints
            elif not constraints:
                # An empty constraint set cannot inject ungrounded assumptions.
                accepted["constraints"] = {}

        required_output = fields.get("required_output")
        if isinstance(required_output, str) and required_output.strip() and grounded(required_output, 0.5):
            result["required_output"] = required_output.strip()
            accepted["required_output"] = result["required_output"]
        return result, accepted

    @staticmethod
    def _decode_json_object(decoded: str) -> Dict[str, Any]:
        """Accept a JSON object even when a model surrounds it with short prose."""
        try:
            candidate = json.loads(decoded)
            if isinstance(candidate, dict):
                return candidate
            raise ValueError(f"Expected JSON object, got {type(candidate).__name__}")
        except JSONDecodeError as whole_output_error:
            decoder = json.JSONDecoder()
            for index, character in enumerate(decoded):
                if character != "{":
                    continue
                try:
                    candidate, _ = decoder.raw_decode(decoded, index)
                except JSONDecodeError:
                    continue
                if isinstance(candidate, dict):
                    return candidate
            raise whole_output_error
