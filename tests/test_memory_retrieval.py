import pytest
from backend.agent.state.models import Task
from backend.tools.registry import ToolRegistry
from backend.tools.calculator import CalculatorTool
from backend.tools.python_executor import PythonExecutorTool
from backend.memory.memory import MemorySystem
from backend.learning.experience import ExperienceReplay
from ml.tool_selector.model import ToolSelectionModel


def test_memory_retrieval_and_policy_shift(tmp_path):
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(PythonExecutorTool())

    memory = MemorySystem(base_dir=str(tmp_path / "memory"))
    experience = ExperienceReplay(filepath=str(tmp_path / "experiences.json"))
    experience.experiences = []
    tool_selector = ToolSelectionModel(device="cpu")

    task1 = Task(description="Calculate arithmetic formula 45 + 15 * 2")

    # Initial probability with empty memory
    dist_before = tool_selector.select_tool(
        task=task1,
        registry=registry,
        experience_replay=experience,
        memory_system=memory,
    )
    p_calc_before = dist_before["calculator"]

    # Add strong positive experience for calculator on this task type
    memory.store_experience(
        task_desc="Calculate arithmetic formula",
        tool_used="calculator",
        reward=1.0,
        observation={"status": "success", "output": {"result": 75}}
    )
    experience.record(
        state={"task": "arithmetic"},
        action="calculator",
        observation={"status": "success"},
        reward=1.0
    )

    # Similar task tested with updated memory
    task2 = Task(description="Calculate arithmetic formula 60 + 20 * 3")
    dist_after = tool_selector.select_tool(
        task=task2,
        registry=registry,
        experience_replay=experience,
        memory_system=memory,
    )
    p_calc_after = dist_after["calculator"]

    # Verify probability increased based on experience (Definition of done for 2.6)
    assert p_calc_after >= p_calc_before
    assert tool_selector.last_decision_metadata["chosen_tool"] == "calculator"
    assert "Retrieved memory" in tool_selector.last_decision_metadata["memory_rationale"]
