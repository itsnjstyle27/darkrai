import pytest

from backend.agent.state.models import Goal
from ml.planner_model.model import TaskDecompositionModel

pytestmark = pytest.mark.slow  # downloads and runs flan-t5 weights


@pytest.fixture(scope="module")
def planner_model():
    return TaskDecompositionModel(model_name="google/flan-t5-small", device="cpu")


def test_planner_initialization(planner_model):
    assert planner_model.model is not None
    assert planner_model.tokenizer is not None


def test_planner_generation(planner_model):
    goal = Goal(
        original_prompt="Buy a laptop under 1000",
        objective="buy_laptop",
        entities=["laptop"],
        constraints={"budget": 1000},
        required_output="receipt",
    )
    tasks = planner_model.generate_plan(goal)

    assert isinstance(tasks, list)
    assert len(tasks) > 0

    # Verify that the returned list contains valid Task objects ready for the Graph Engine
    for task in tasks:
        assert hasattr(task, "task_id")
        assert hasattr(task, "description")
        assert hasattr(task, "dependencies")
