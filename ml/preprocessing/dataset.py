"""Schema of the goal-understanding training data."""

from typing import Any, Dict, List

from pydantic import BaseModel


class GoalExample(BaseModel):
    prompt: str
    objective: str
    entities: List[str]
    constraints: Dict[str, Any]
    required_output: str
