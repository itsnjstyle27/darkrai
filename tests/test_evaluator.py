import pytest

from backend.agent.state.models import Task
from ml.evaluator.model import EvaluatorModel

pytestmark = pytest.mark.slow  # downloads and runs flan-t5 weights


@pytest.fixture(scope="module")
def evaluator():
    return EvaluatorModel(model_name="google/flan-t5-small", device="cpu")


def test_evaluator_success(evaluator):
    task = Task(description="Calculate 2 + 2")
    action = "Used calculator tool with expression '2 + 2'"
    observation = {"status": "success", "output": {"result": 4}, "error": None}

    evaluation = evaluator.evaluate(task, action, observation)

    assert "success_probability" in evaluation
    assert "quality_score" in evaluation
    assert "complete" in evaluation
    assert "failure_reason" in evaluation
    assert isinstance(evaluation["complete"], bool)


def test_evaluator_failure(evaluator):
    task = Task(description="Fetch latest news")
    action = "Used python script to fetch news"
    observation = {"status": "error", "output": None, "error": "Connection Timeout"}

    evaluation = evaluator.evaluate(task, action, observation)

    assert isinstance(evaluation["complete"], bool)
    assert evaluation["success_probability"] <= 1.0
