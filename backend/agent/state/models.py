import json
import uuid
from enum import StrEnum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class TaskStatus(StrEnum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    BLOCKED = "blocked"
    RETRYING = "retrying"
    CANCELLED = "cancelled"
    AWAITING_APPROVAL = "awaiting_approval"
    AWAITING_CLARIFICATION = "awaiting_clarification"


class Goal(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    original_prompt: str
    objective: str
    entities: List[str] = Field(default_factory=list)
    constraints: Dict[str, Any] = Field(default_factory=dict)
    required_output: str


class Observation(BaseModel):
    status: str
    output: Any
    error: Optional[str] = None
    execution_time: float = 0.0
    evidence: Optional[Dict[str, Any]] = None

    @field_validator("output")
    def validate_output(cls, v, info):
        # 0, False, and [] are real answers; only a missing payload is an error.
        if v in (None, "", {}) and info.data.get("status") == "success":
            raise ValueError("Output cannot be empty on success")
        return v


class Task(BaseModel):
    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    description: str
    status: TaskStatus = TaskStatus.PENDING
    dependencies: List[str] = Field(default_factory=list)
    selected_tool: Optional[str] = None
    attempts: int = 0
    max_attempts: int = 3
    observation: Optional[Observation] = None
    evaluation: Optional[Dict[str, Any]] = None
    reward: Optional[float] = None
    attempt_history: List[Dict[str, Any]] = Field(default_factory=list)
    excluded_tools: List[str] = Field(default_factory=list)
    # Why the latest retry differs from the failed attempt. Kept separate from the
    # description so tool arguments and memory keys stay tied to the user's task.
    recovery_note: Optional[str] = None
    # Tool proposed by the planner; a feature for the tool policy, not a command.
    suggested_tool: Optional[str] = None
    # How the request was read (``understanding.router.Understanding.details``), shown with the answer.
    understanding: Optional[Dict[str, Any]] = None


class AgentState(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    goal: Optional[Goal] = None
    tasks: Dict[str, Task] = Field(default_factory=dict)
    available_tools: List[str] = Field(default_factory=list)
    memory_context: List[Dict[str, Any]] = Field(default_factory=list)
    resource_constraints: Dict[str, Any] = Field(default_factory=dict)
    previous_actions: List[Dict[str, Any]] = Field(default_factory=list)
    current_plan: List[str] = Field(default_factory=list)
    is_paused: bool = False
    is_cancelled: bool = False
    pending_evaluation_task_id: Optional[str] = None
    final_answer: Optional[str] = None
    # What a follow-up question may refer to (``understanding.dialogue.remember``).
    conversation: Optional[Dict[str, Any]] = None
    snapshots: List[Dict[str, Any]] = Field(default_factory=list)

    def to_vector_text(self) -> str:
        """Text form of the state, used as model input."""
        goal_details = (
            json.dumps(self.goal.model_dump(mode="json", exclude={"id"}), ensure_ascii=False, sort_keys=True)
            if self.goal
            else "None"
        )

        def task_line(task: Task) -> str:
            return (
                f"{task.task_id} attempts={task.attempts}/{task.max_attempts} "
                f"tool={task.selected_tool or 'none'} deps={','.join(task.dependencies) or 'none'}: {task.description}"
            )

        groups = [
            ("COMPLETED", {TaskStatus.SUCCESS}),
            ("ACTIVE", {TaskStatus.READY, TaskStatus.RUNNING, TaskStatus.RETRYING}),
            ("PENDING", {TaskStatus.PENDING, TaskStatus.BLOCKED}),
            ("FAILED", {TaskStatus.FAILED, TaskStatus.CANCELLED}),
        ]
        task_sections = []
        for label, statuses in groups:
            members = [task_line(task) for task in self.tasks.values() if task.status in statuses]
            task_sections.append(f"{label} ({len(members)}): {' | '.join(members) or 'none'}")
        observation_lines = [
            f"{task.task_id}: {task.observation.status}; error={task.observation.error or 'none'}; "
            f"output={str(task.observation.output)[:300]}"
            for task in self.tasks.values()
            if task.observation is not None
        ]
        action_lines = [
            f"{action.get('task_id')}:{action.get('tool')}:{action.get('status')}"
            for action in self.previous_actions[-5:]
        ]
        return "\n".join(
            [
                f"GOAL: {self.goal.objective if self.goal else 'None'}",
                f"GOAL DETAILS: {goal_details}",
                f"PLAN: {'; '.join(self.current_plan) or 'none'}",
                *task_sections,
                f"OBSERVATIONS: {' | '.join(observation_lines) or 'none'}",
                f"MEMORY CONTEXT: {str(self.memory_context[-5:])[:1500]}",
                f"PREVIOUS ACTIONS: {', '.join(action_lines) or 'none'}",
                f"AVAILABLE TOOLS: {', '.join(self.available_tools)}",
                f"RESOURCE CONSTRAINTS: {self.resource_constraints}",
                f"SESSION CONTROL: paused={self.is_paused}; cancelled={self.is_cancelled}",
            ]
        )

    def snapshot(self, step_name: str = "") -> Dict[str, Any]:
        """Creates an explicit serializable snapshot of the entire agent state."""
        snap = {
            "session_id": self.session_id,
            "step_name": step_name,
            "goal": self.goal.model_dump() if self.goal else None,
            "tasks": {tid: t.model_dump() for tid, t in self.tasks.items()},
            "available_tools": list(self.available_tools),
            "memory_context": list(self.memory_context),
            "previous_actions": list(self.previous_actions),
            "current_plan": list(self.current_plan),
            "resource_constraints": dict(self.resource_constraints),
            "is_paused": self.is_paused,
            "is_cancelled": self.is_cancelled,
            "pending_evaluation_task_id": self.pending_evaluation_task_id,
            "final_answer": self.final_answer,
            "conversation": self.conversation,
        }
        self.snapshots.append(snap)
        return snap
