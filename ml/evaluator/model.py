import json
import logging
import os
from typing import Any, Dict, Optional

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from backend.agent.state.models import Task
from ml.evaluator.rule_based import RuleBasedEvaluator

logger = logging.getLogger(__name__)


class EvaluatorModel:
    """
    ML Evaluator (Section 11).
    Responsible for judging the execution result, independent from the actor.
    Outputs a structured JSON evaluation including success probability and failure reasons.
    """

    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        model_name = model_name or os.getenv("DARKRAI_EVALUATOR_MODEL_PATH") or "google/flan-t5-small"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading EvaluatorModel ({model_name}) on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)

    def generate_prompt(self, task: Task, action: str, observation: Dict[str, Any], state_context: str = "") -> str:
        # Prevent massive observation dumps from breaking context length
        obs_str = json.dumps(observation)[:500]
        prompt = (
            "Evaluate the result of the following task execution. "
            "Output a JSON object with keys: 'success_probability' (float 0-1), "
            "'quality_score' (float 0-1), 'complete' (boolean), and 'failure_reason' (string or null).\n"
            f"Task: {task.description}\n"
            f"Action Taken: {action}\n"
            f"Observation: {obs_str}\n"
            f"Shared Agent State: {state_context[:1500] or 'not provided'}\n"
            "JSON:"
        )
        return prompt

    def evaluate(self, task: Task, action: str, observation: Dict[str, Any], state_context: str = "") -> Dict[str, Any]:
        """
        Evaluates the task execution observation and returns a structured JSON evaluation.
        """
        prompt = self.generate_prompt(task, action, observation, state_context)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
            )

        decoded = str(self.tokenizer.decode(outputs[0], skip_special_tokens=True))

        try:
            parsed = json.loads(decoded)
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object, got {type(parsed).__name__}: {decoded}")
            required_fields = {"success_probability", "quality_score", "complete", "failure_reason"}
            if not required_fields.issubset(parsed):
                raise ValueError(f"Evaluation is missing required fields: {sorted(required_fields - set(parsed))}")
            success_probability = float(parsed.get("success_probability", 0.0))
            quality_score = float(parsed.get("quality_score", 0.0))
            if not 0.0 <= success_probability <= 1.0 or not 0.0 <= quality_score <= 1.0:
                raise ValueError("Evaluation scores must be between zero and one")
            complete = parsed.get("complete", False)
            if not isinstance(complete, bool):
                raise ValueError("complete must be a boolean")
            failure_reason = parsed.get("failure_reason")
            if failure_reason is not None and not isinstance(failure_reason, str):
                raise ValueError("failure_reason must be a string or null")
            if observation.get("status") != "success":
                complete = False
            return {
                "success_probability": success_probability,
                "quality_score": quality_score,
                "complete": complete,
                "failure_reason": failure_reason,
                "evaluator": "model",
            }
        except (json.JSONDecodeError, ValueError, TypeError) as e:
            # Base or under-trained checkpoints often emit non-JSON text. Fall back to
            # the evidence-based judge and label the verdict so dashboards stay honest.
            logger.warning(f"EvaluatorModel fallback triggered. Output: '{decoded}'. Reason: {e}")
            verdict = RuleBasedEvaluator().evaluate(task, action, observation, state_context)
            verdict["evaluator"] = "model_fallback"
            return verdict
