import json
import logging
import os
import uuid
from typing import List, Optional, Set

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from backend.agent.state.models import Goal, Task
from ml.planner_model.rule_based import RuleBasedPlanner

logger = logging.getLogger(__name__)


class TaskDecompositionModel:
    """
    NLP Model responsible for breaking down a high-level Goal into a sequence of
    executable subtasks, maintaining a DAG of dependencies.
    """

    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        model_name = model_name or os.getenv("DARKRAI_PLANNER_MODEL_PATH") or "google/flan-t5-small"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading TaskDecompositionModel ({model_name}) on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        self.source = "model"
        self.last_source = "model"

    def generate_prompt(self, goal: Goal, state_context: str = "") -> str:
        prompt = (
            "Decompose the following goal into a JSON array of tasks. "
            "Each task must have keys: 'task_id' (string), 'description' (string), and 'dependencies' (list of task_ids).\n"
            f"Objective: {goal.objective}\n"
            f"Entities: {', '.join(goal.entities)}\n"
            f"Constraints: {json.dumps(goal.constraints)}\n"
            f"Required Output: {goal.required_output}\n"
            f"Shared Agent State: {state_context[:1200] or 'initial planning state'}\n"
            "JSON Array:"
        )
        return prompt

    def generate_plan(self, goal: Goal, state_context: str = "") -> List[Task]:
        """
        Generates a list of Task objects representing the DAG.
        """
        prompt = self.generate_prompt(goal, state_context)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
            )

        decoded = str(self.tokenizer.decode(outputs[0], skip_special_tokens=True))

        try:
            tasks_data = json.loads(decoded)
            if not isinstance(tasks_data, list):
                raise ValueError("Expected a JSON array of tasks.")

            if not tasks_data or not all(isinstance(item, dict) for item in tasks_data):
                raise ValueError("Task array must contain non-empty task objects")
            raw_ids = [str(item.get("task_id") or f"task_{index + 1}") for index, item in enumerate(tasks_data)]
            if len(set(raw_ids)) != len(raw_ids):
                raise ValueError("Task ids must be unique")
            ids = [str(uuid.uuid4()) for _ in tasks_data]
            id_map = dict(zip(raw_ids, ids, strict=True))
            known_ids = set(raw_ids)
            tasks = []
            for task_id, raw_id, item in zip(ids, raw_ids, tasks_data, strict=True):
                description = item.get("description")
                dependencies = item.get("dependencies", [])
                if not isinstance(description, str) or not description.strip():
                    raise ValueError("Every task needs a non-empty description")
                if not isinstance(dependencies, list) or not all(isinstance(dep, str) for dep in dependencies):
                    raise ValueError("Task dependencies must be a string array")
                if any(dep not in known_ids or dep == raw_id for dep in dependencies):
                    raise ValueError("Task dependencies must reference other task ids")
                tasks.append(
                    Task(
                        task_id=task_id,
                        description=description.strip(),
                        dependencies=[id_map[dep] for dep in dependencies],
                    )
                )
            self._validate_acyclic(tasks)
            self.last_source = "model"
            return tasks

        except (json.JSONDecodeError, ValueError) as e:
            # Base flan-t5 cannot emit JSON braces, so un-tuned checkpoints land here.
            # Use the deterministic step splitter rather than placeholder tasks.
            logger.warning(f"Failed to parse task graph from model output: {decoded}. Error: {e}")
            self.last_source = "model_fallback"
            return RuleBasedPlanner().decompose(goal, state_context)

    @staticmethod
    def _validate_acyclic(tasks: List[Task]) -> None:
        dependencies = {task.task_id: set(task.dependencies) for task in tasks}
        completed: Set[str] = set()
        while dependencies:
            ready = {task_id for task_id, deps in dependencies.items() if deps.issubset(completed)}
            if not ready:
                raise ValueError("Task dependencies contain a cycle")
            completed.update(ready)
            for task_id in ready:
                dependencies.pop(task_id)

    def decompose(self, goal: Goal, state_context: str = "") -> List[Task]:
        """Alias used by AgentRuntime."""
        return self.generate_plan(goal, state_context)
