"""
Integration tests for the full AgentRuntime loop.
"""
import asyncio
import pytest
from backend.agent.runtime.agent_runtime import AgentRuntime
from backend.agent.state.models import TaskStatus
from backend.learning.experience import ExperienceReplay


@pytest.fixture(scope="module")
def runtime(tmp_path_factory):
    """Shared runtime across tests — models load once."""
    events = []
    tmp = tmp_path_factory.mktemp("exp")
    exp_path = str(tmp / "experiences.json")

    def collect(e):
        events.append(e)

    rt = AgentRuntime(event_callback=collect)
    # Point experience replay to a temp path so it doesn't collide with prod data
    rt.experience = ExperienceReplay(filepath=exp_path)
    rt._test_events = events
    return rt


def test_runtime_end_to_end(runtime):
    """
    Full agent loop: a simple math goal should be decomposed,
    the calculator selected, executed, and evaluated.
    """
    state = asyncio.run(runtime.run("Calculate the sum of 100 and 200"))

    assert state is not None
    assert state.goal is not None
    assert len(state.tasks) > 0

    event_types = {e["event"] for e in runtime._test_events}
    assert "goal_parsed" in event_types
    assert "dag_built" in event_types
    assert "complete" in event_types


def test_runtime_emits_tool_selection(runtime):
    """Verify tool_selected events with probability distributions are emitted."""
    runtime._test_events.clear()
    asyncio.run(runtime.run("Calculate 50 multiplied by 3"))

    tool_events = [e for e in runtime._test_events if e["event"] == "tool_selected"]
    assert len(tool_events) > 0
    for ev in tool_events:
        assert "tool" in ev
        assert "distribution" in ev
        assert isinstance(ev["distribution"], dict)
        assert abs(sum(ev["distribution"].values()) - 1.0) < 1e-4


def test_experience_recorded(runtime):
    """After runs, experience replay should contain logged entries."""
    assert len(runtime.experience.experiences) > 0
    for exp in runtime.experience.experiences:
        assert "action" in exp
        assert "reward" in exp
        assert "observation" in exp
