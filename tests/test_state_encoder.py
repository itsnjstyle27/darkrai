import os
import shutil
import pytest
from backend.agent.state.models import AgentState, Goal, Task, TaskStatus
from backend.agent.state.state_encoder import StateEncoder


def test_state_encoder_snapshot_and_reconstruction(tmp_path):
    snapshot_dir = str(tmp_path / "snapshots")
    encoder = StateEncoder(snapshot_dir=snapshot_dir)

    goal = Goal(
        original_prompt="Calculate 50 + 20 and evaluate",
        objective="Compute sum",
        required_output="number"
    )
    t1 = Task(task_id="t1", description="Calculate 50 + 20", status=TaskStatus.SUCCESS, selected_tool="calculator")
    t2 = Task(task_id="t2", description="Evaluate result", status=TaskStatus.READY, dependencies=["t1"])

    state = AgentState(
        session_id="test-session-123",
        goal=goal,
        tasks={"t1": t1, "t2": t2},
        available_tools=["calculator", "python"],
        current_plan=["Calculate 50 + 20", "Evaluate result"],
        previous_actions=[{"task_id": "t1", "tool": "calculator", "status": "success"}]
    )

    # 1. Text encoding check
    text_rep = encoder.encode_text(state)
    assert "GOAL: Compute sum" in text_rep
    assert "COMPLETED (1)" in text_rep
    assert "PREVIOUS ACTIONS: t1:calculator:success" in text_rep

    # 2. Persist snapshot
    filepath = encoder.persist_snapshot(state, step_name="step_1")
    assert os.path.exists(filepath)

    # 3. Reconstruct state from snapshot
    snap_data = state.snapshots[-1]
    reconstructed = encoder.reconstruct_from_snapshot(snap_data)
    assert reconstructed.session_id == "test-session-123"
    assert reconstructed.goal.objective == "Compute sum"
    assert len(reconstructed.tasks) == 2
    assert reconstructed.tasks["t1"].status == TaskStatus.SUCCESS
    assert reconstructed.tasks["t1"].selected_tool == "calculator"

    # Cleanup
    if os.path.exists(snapshot_dir):
        shutil.rmtree(snapshot_dir, ignore_errors=True)
