"""Deterministic task decomposition used when no fine-tuned planner is configured.

Splits a goal only at explicit step boundaries (new lines, semicolons, numbered
steps, or "and <verb> ..." clauses that carry their own numbers). Chained
arithmetic such as "multiply 72 by 6, then add 35" stays one task, and a step
that refers back to an earlier result ("then double it") depends on it.
"""

import re
from typing import List

from backend.agent.state.models import Goal, Task
from backend.agent.text_rules import REFERENCE_PATTERN, normalize

_STEP_VERBS = (
    r"(?:compute|calculate|find|determine|evaluate|get|return|list|print|sort|count|show|work\s+out|what\s+is|"
    r"save|write|export|store|search|look\s+up)"
)
_OPERATION_VERBS = r"\b(?:add|subtract|multiply|divide|double|halve|square|cube|raise|increase|decrease)\b"
# "save a report of the results" is a step of its own that needs every earlier result.
_REPORT_STEP = r"\b(?:save|write|export|store)\b.*\b(?:report|file|summary|results?)\b"


class RuleBasedPlanner:
    source = "rule_based"

    def split_goal(self, text: str) -> List[str]:
        value = re.sub(r"\.\s+then\b", ", then", text.strip(), flags=re.IGNORECASE)
        value = re.sub(r"(?:^|\n)\s*(?:\d+[.)]|[-*•])\s+", "\n", value)
        pieces = re.split(rf"\n+|;\s*|,?\s+and\s+(?=(?!then\b){_STEP_VERBS}\b)", value, flags=re.IGNORECASE)
        steps: List[str] = []
        for piece in (p.strip(" .") for p in pieces):
            if not piece:
                continue
            if (
                steps
                and not re.search(r"\d", normalize(piece))
                and not re.search(_OPERATION_VERBS, piece, re.IGNORECASE)
                and not re.search(_REPORT_STEP, piece, re.IGNORECASE)
            ):
                # Steps without data or an operation ("and report it") describe presentation, not new work.
                steps[-1] = f"{steps[-1]} and {piece}"
            else:
                steps.append(piece)
        return steps or [text.strip()]

    def decompose(self, goal: Goal, state_context: str = "") -> List[Task]:
        tasks: List[Task] = []
        for step in self.split_goal(goal.original_prompt or goal.objective):
            if tasks and re.search(_REPORT_STEP, step, re.IGNORECASE):
                dependencies = [task.task_id for task in tasks]
            elif tasks and REFERENCE_PATTERN.search(step):
                dependencies = [tasks[-1].task_id]
            else:
                dependencies = []
            tasks.append(Task(description=step, dependencies=dependencies))
        return tasks

    generate_plan = decompose
