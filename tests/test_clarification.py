"""Ask instead of failing: detection, the runtime pause, and the API."""

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.agent.executor.clarify import detect
from backend.agent.runtime.agent_runtime import AgentRuntime
from backend.agent.runtime.services import AgentServices
from backend.api.main import app
from backend.documents.store import DocumentStore
from backend.learning.experience import ExperienceReplay
from backend.memory.memory import MemorySystem
from backend.tools.reliability import ToolReliabilityTracker
from ml.policy.bandit import LinUCBPolicy

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def services(tmp_path):
    store = DocumentStore(base_dir=str(tmp_path / "documents"))
    for path in sorted((EXAMPLES / "datasets").glob("*.csv")):
        store.ingest(path.name, path.read_bytes())
    return AgentServices(
        experience=ExperienceReplay(filepath=str(tmp_path / "experience.json")),
        memory=MemorySystem(base_dir=str(tmp_path / "memory")),
        reliability=ToolReliabilityTracker(filepath=str(tmp_path / "reliability.json")),
        documents=store,
        policy=LinUCBPolicy(persist=False),
        llm=None,
        language_mode="rules",
    )


def datasets(services):
    return {r["name"]: services.documents.dataset_meta(r) for r in services.documents.list("dataset")}


@pytest.mark.parametrize(
    "text, kind, options, rewritten",
    [
        (
            "What is the average revenu in the sales dataset?",
            "column",
            ["revenue"],
            "What is the average revenue in the sales dataset?",
        ),
        ("Which student has the best CGPA?", "direction", ["highest", "lowest"], "Which student has the highest CGPA?"),
        (
            "What is the total revenue from the Central region in the sales dataset?",
            "value",
            ["East", "North", "South", "West"],
            None,
        ),
    ],
)
def test_detects_fixable_causes(services, text, kind, options, rewritten):
    clarification = detect(text, datasets(services))
    assert clarification is not None and clarification.kind == kind
    assert clarification.options == options
    if rewritten:
        assert clarification.apply(text, options[0]) == rewritten


def test_clear_requests_are_not_questioned(services):
    assert detect("What is the total revenue by region in the sales dataset?", datasets(services)) is None
    assert detect("Book a taxi to the station", datasets(services)) is None


def _run(services, prompt, handler=None):
    events = []
    runtime = AgentRuntime(event_callback=events.append, services=services, clarification_handler=handler)
    asyncio.run(runtime.run(prompt))
    return events


def test_answer_rewrites_the_task_and_the_run_succeeds(services):
    asked = []
    events = _run(services, "best region", lambda q: asked.append(q) or "revenue")
    assert asked and set(asked[0]["options"]) == {"revenue", "units"}
    complete = next(e for e in events if e["event"] == "complete")
    assert complete["tasks_succeeded"] == complete["tasks_total"] == 1
    assert any("South: 7720000" in str(output) for output in complete["final_outputs"].values())
    resolved = next(e for e in events if e["event"] == "clarification_resolved")
    assert resolved["choice"] == "revenue"


def test_a_typo_is_corrected_and_the_answer_says_how_it_was_read(services):
    events = _run(services, "What is the average revenu in the sales dataset?", lambda q: pytest.fail("asked"))
    complete = next(e for e in events if e["event"] == "complete")
    assert any("1790166.6667" in str(output) for output in complete["final_outputs"].values())
    answer = next(e for e in events if e["event"] == "answer")
    assert answer["items"][0]["title"] == "Average revenue"


def test_unanswered_question_fails_honestly_and_says_why(services):
    events = _run(services, "best region", lambda q: None)
    complete = next(e for e in events if e["event"] == "complete")
    assert complete["tasks_succeeded"] == 0
    executed = [e for e in events if e["event"] == "task_executed"]
    assert any("Needs clarification" in str(e["observation"].get("error")) for e in executed)


def test_decline_policy_never_asks(services):
    services.clarification_policy = "decline"
    events = _run(services, "What is the average revenu in the sales dataset?")
    assert not any(e["event"] == "clarification_required" for e in events)


def test_clarification_endpoint_requires_an_active_run():
    client = TestClient(app)
    response = client.post("/api/v1/agent/sessions/missing/clarifications/t1", json={"choice": "revenue"})
    assert response.status_code == 404
