import pytest
from backend.agent.planner.replanner import Replanner
from backend.agent.state.models import Task, TaskStatus, Observation
from backend.memory.memory import MemorySystem


def test_replanner_strategy_diversity_and_tool_exclusion(tmp_path):
    replanner = Replanner()
    memory = MemorySystem(base_dir=str(tmp_path / "memory"))

    task = Task(
        task_id="t-replan-1",
        description="Compute sum of list [1, 2, 3]",
        selected_tool="python",
        attempts=1,
        max_attempts=3,
        observation=Observation(status="error", output=None, error="SyntaxError: invalid syntax")
    )

    # First replan after Python failure
    replanned_task = replanner.replan(task, state_summary="Task failed with python", memory_system=memory)

    assert replanned_task.task_id == "t-replan-1"
    assert replanned_task.status == TaskStatus.READY
    assert replanned_task.selected_tool is None
    assert "python" in replanned_task.excluded_tools
    assert len(replanned_task.attempt_history) == 1
    assert replanned_task.attempt_history[0]["tool"] == "python"
    assert replanned_task.description == "Compute sum of list [1, 2, 3]"
    assert "Do not reuse python" in replanned_task.recovery_note

    # Record recovery success when alternative tool works
    replanned_task.selected_tool = "calculator"
    replanned_task.reward = 0.95
    replanner.record_recovery_success(replanned_task, memory)

    matches = memory.strategy.search("Compute sum of list", top_k=1)
    assert len(matches) > 0
    assert matches[0]["metadata"]["strategy"] == ["calculator"]
