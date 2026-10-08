from fastapi.testclient import TestClient

from backend.api.main import app
from backend.config.settings import settings

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["message"] == "Welcome to Darkrai API"


def test_get_tools():
    response = client.get(f"{settings.API_V1_STR}/tools")
    assert response.status_code == 200
    tools = response.json()
    assert isinstance(tools, list)
    assert {tool["tool_id"] for tool in tools} == {
        "calculator",
        "python",
        "document_search",
        "web_search",
        "web_fetch",
        "report_writer",
    }
    assert next(t for t in tools if t["tool_id"] == "report_writer")["requires_approval"] is True


def test_get_learning_metrics():
    response = client.get(f"{settings.API_V1_STR}/learning/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "success_rate" in data


def test_get_tool_reliability():
    response = client.get(f"{settings.API_V1_STR}/tools/reliability")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, dict)


def test_get_model_registry():
    response = client.get(f"{settings.API_V1_STR}/models/registry")
    assert response.status_code == 200
    data = response.json()
    assert "goal_model" in data


def test_submit_feedback():
    from backend.database.db import DatabaseRepository

    DatabaseRepository.create_or_update_session("feedback-session", "Compute 2 + 2", status="completed")
    response = client.post(
        f"{settings.API_V1_STR}/agent/feedback",
        json={"session_id": "feedback-session", "task_desc": "Compute 2 + 2", "tool_used": "calculator", "feedback": 1},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "feedback_recorded"


def test_feedback_rejects_unknown_session_and_tool():
    unknown_session = client.post(
        f"{settings.API_V1_STR}/agent/feedback",
        json={"session_id": "missing", "task_desc": "math", "tool_used": "calculator", "feedback": 1},
    )
    assert unknown_session.status_code == 404
    from backend.database.db import DatabaseRepository

    DatabaseRepository.create_or_update_session("feedback-session-2", "math", status="completed")
    unknown_tool = client.post(
        f"{settings.API_V1_STR}/agent/feedback",
        json={"session_id": "feedback-session-2", "task_desc": "math", "tool_used": "calc", "feedback": 1},
    )
    assert unknown_tool.status_code == 422


def test_get_history():
    response = client.get(f"{settings.API_V1_STR}/agent/history")
    assert response.status_code == 200
    assert "sessions" in response.json()


def test_memory_experiences():
    response = client.get(f"{settings.API_V1_STR}/memory/experiences")
    assert response.status_code == 200
    assert "episodic" in response.json()
