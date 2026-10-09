"""LLM planner: goal → validated task DAG, with the rule-based planner as fallback."""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, List, Optional

from backend.agent.state.models import Goal, Task
from backend.llm.grounding import plan_drops_numbers
from backend.llm.provider import LLMError, LLMProvider
from backend.llm.structured import UsageMeter, complete_json

logger = logging.getLogger(__name__)

MAX_TASKS = 6

SYSTEM_PROMPT = """You are the planning component of Darkrai, an agent runtime that executes \
tasks with a fixed set of tools. Decompose the user's goal into the smallest set of steps that \
the tools can execute.

Rules:
- Each task must be completable by exactly one tool call. Prefer one task when one call suffices.
- A tool only sees its own task description and the outputs of the tasks it depends on, so every \
description must be self-contained: copy the concrete numbers, names, and data from the goal into it.
- When a step needs an earlier result, list that task's id in depends_on and refer to it as \
"the result of <id>". Dependencies may only point to earlier tasks.
- Choose the most suitable tool for each task from the catalog. Do not invent tools.
- If part of the goal cannot be done with these tools, still plan the parts that can.
- At most 6 tasks. Task ids are t1, t2, ... in order."""


class LLMPlanner:
    source = "llm"

    def __init__(self, llm: LLMProvider, tool_catalog: List[Dict[str, Any]], fallback: Any):
        self.llm = llm
        self.tool_catalog = tool_catalog
        self.fallback = fallback
        self.last_source = "llm"
        self.meter: Optional[UsageMeter] = None

    def _schema(self) -> Dict[str, Any]:
        tool_ids = [tool["tool_id"] for tool in self.tool_catalog]
        return {
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "description": {"type": "string"},
                            "depends_on": {"type": "array", "items": {"type": "string"}},
                            "tool": {"type": "string", "enum": tool_ids},
                        },
                        "required": ["id", "description", "depends_on", "tool"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["tasks"],
            "additionalProperties": False,
        }

    @staticmethod
    def _validate(data: Any) -> Optional[str]:
        tasks = data.get("tasks", [])
        if not 1 <= len(tasks) <= MAX_TASKS:
            return f"Plan must contain between 1 and {MAX_TASKS} tasks, got {len(tasks)}."
        seen: List[str] = []
        for task in tasks:
            if not task["description"].strip():
                return f"Task {task['id']} has an empty description."
            if task["id"] in seen:
                return f"Duplicate task id {task['id']}."
            unknown = [dep for dep in task["depends_on"] if dep not in seen]
            if unknown:
                return f"Task {task['id']} depends on {unknown}, which are not earlier task ids."
            seen.append(task["id"])
        return None

    def _prompt(self, goal: Goal, resources: str = "") -> str:
        catalog = "\n".join(
            f"- {tool['tool_id']}: {tool.get('usage_hint') or tool['description']}" for tool in self.tool_catalog
        )
        notes = f"\nAvailable resources:\n{resources}\n" if resources else ""
        return f"Tool catalog:\n{catalog}\n{notes}\nGoal: {goal.original_prompt or goal.objective}"

    def decompose(self, goal: Goal, state_context: str = "") -> List[Task]:
        try:
            data = complete_json(
                self.llm,
                purpose="plan",
                system=SYSTEM_PROMPT,
                prompt=self._prompt(goal, state_context),
                schema=self._schema(),
                validate=self._validate,
                effort="medium",
                meter=self.meter,
            )
        except LLMError as exc:
            logger.warning("LLM planner failed, using rule-based plan: %s", exc)
            self.last_source = "llm_fallback"
            return self.fallback.decompose(goal, state_context)
        dropped = plan_drops_numbers(goal.original_prompt or goal.objective, [t["description"] for t in data["tasks"]])
        if dropped:
            # A plan that loses the goal's data cannot be answered correctly by any later step.
            logger.warning("LLM plan rejected, using rule-based plan: %s", dropped)
            self.last_source = "llm_fallback"
            return self.fallback.decompose(goal, state_context)

        id_map = {item["id"]: str(uuid.uuid4()) for item in data["tasks"]}
        self.last_source = "llm"
        return [
            Task(
                task_id=id_map[item["id"]],
                description=item["description"].strip(),
                dependencies=[id_map[dep] for dep in item["depends_on"]],
                suggested_tool=item["tool"],
            )
            for item in data["tasks"]
        ]
