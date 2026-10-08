import pytest

from ml.goal_model.model import GoalUnderstandingModel

pytestmark = pytest.mark.slow  # downloads and runs flan-t5 weights


@pytest.fixture(scope="module")
def goal_model():
    # Use google/flan-t5-small for testing as it is extremely lightweight
    return GoalUnderstandingModel(model_name="google/flan-t5-small", device="cpu")


def test_goal_understanding_initialization(goal_model):
    assert goal_model.model is not None
    assert goal_model.tokenizer is not None
    assert goal_model.device == "cpu"


def test_goal_understanding_parsing(goal_model):
    prompt = "Research five laptops under 70000 suitable for machine learning and create a report."
    goal_dict = goal_model.parse_goal(prompt)

    # parse_goal now returns a dict; the AgentRuntime constructs the Goal object.
    assert isinstance(goal_dict, dict)
    assert "objective" in goal_dict
    assert "entities" in goal_dict
    assert "constraints" in goal_dict
    assert "required_output" in goal_dict
    # Regardless of zero-shot or fallback, the objective must be a non-empty string
    assert isinstance(goal_dict["objective"], str)
    assert len(goal_dict["objective"]) > 0
    assert isinstance(goal_dict["entities"], list)
    assert isinstance(goal_dict["constraints"], dict)
