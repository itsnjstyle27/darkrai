"""Whole conversations: what the user reads after each question, and what the API stores of it."""

import asyncio
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.agent.runtime.agent_runtime import AgentRuntime
from backend.agent.runtime.services import AgentServices
from backend.api.main import app
from backend.database.db import DatabaseRepository
from backend.documents.store import DocumentStore
from backend.learning.experience import ExperienceReplay
from backend.memory.memory import MemorySystem
from backend.tools.reliability import ToolReliabilityTracker
from ml.answerability.model import FEATURES, load_model
from ml.policy.bandit import LinUCBPolicy

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="module")
def services(tmp_path_factory):
    folder = tmp_path_factory.mktemp("conversation")
    store = DocumentStore(base_dir=str(folder / "documents"))
    for path in [*sorted((EXAMPLES / "datasets").glob("*.csv")), *sorted((EXAMPLES / "documents").glob("*.md"))]:
        store.ingest(path.name, path.read_bytes())
    return AgentServices(
        experience=ExperienceReplay(filepath=str(folder / "experience.json")),
        memory=MemorySystem(base_dir=str(folder / "memory")),
        reliability=ToolReliabilityTracker(filepath=str(folder / "reliability.json")),
        documents=store,
        policy=LinUCBPolicy(persist=False),
        llm=None,
        language_mode="rules",
    )


def _ask(services, *questions):
    """The answer event of each question, asked one after the other in the same conversation."""
    answers, context = [], None
    for question in questions:
        events = []
        runtime = AgentRuntime(event_callback=events.append, services=services)
        context = asyncio.run(runtime.run(question, conversation=context)).conversation
        answers.append(next(event for event in events if event["event"] == "answer"))
    return answers


def test_a_conversation_about_a_table(services):
    first, second, third = _ask(services, "total revenue in north", "what about south?", "which product?")
    assert first["items"][0]["headline"] == "4,170,000"
    assert second["items"][0]["headline"] == "7,720,000"
    assert third["items"][0]["headline"] == "Aurora"
    assert second["suggestions"] and "what about south" not in [s.lower().strip("?") for s in second["suggestions"]]


def test_two_questions_get_two_answers(services):
    (answer,) = _ask(services, "30 percent of 90 and total units by region")
    assert [item["kind"] for item in answer["items"]] == ["number", "table"]
    assert answer["items"][0]["headline"] == "27"


def test_a_short_question_about_a_document_quotes_it(services):
    (answer,) = _ask(services, "learning budget")
    item = answer["items"][0]
    assert item["kind"] == "passage" and "40,000" in item["text"]
    assert item["source"]["document"] == "northwind_employee_handbook.md"


def test_what_the_files_do_not_say_is_not_answered(services):
    for answer in _ask(services, "what colour is the aurora robot?", "total revenue for drones"):
        assert [item["kind"] for item in answer["items"]] == ["failure"]
    assert "drones" in answer["answer"]


def test_a_passage_about_something_else_is_shown_but_not_as_the_answer(services):
    """The handbook has annual and sick leave only, and quoting either as maternity leave would be wrong."""
    for answer in _ask(services, "maternity leave days", "unpaid leave days"):
        (item,) = answer["items"]
        assert item["kind"] == "failure" and "closest passage" not in item["text"] or item["closest"]
    (answer,) = _ask(services, "How fast does Aurora move when people are nearby?")
    assert "closest passage" in answer["answer"] and "No single file" not in answer["answer"]
    (answer,) = _ask(services, "sick leave days")
    assert "12 days" in answer["items"][0]["text"]


def test_a_new_calculation_stays_with_the_rows_of_the_last_answer(services):
    answers = _ask(services, "total revenue from Aurora", "how many units?", "and overall?")
    assert [answer["items"][0]["headline"] for answer in answers] == ["19,462,000", "11", "161"]
    answers = _ask(services, "which product sold the most units", "what is its revenue")
    assert answers[-1]["items"][0]["headline"] == "1,120,000"


def test_small_talk_runs_no_tool(services):
    events = []
    asyncio.run(AgentRuntime(event_callback=events.append, services=services).run("hello"))
    assert not any(event["event"] == "tool_selected" for event in events)
    assert "Hello" in next(event for event in events if event["event"] == "answer")["answer"]


def test_the_passage_checker_file_is_complete():
    model = load_model()
    assert len(model["weights"]) == len(model["mean"]) == len(model["scale"]) == len(FEATURES)
    assert 0 < model["thresholds"]["subject_present"] < model["thresholds"]["subject_missing"] < 1


def _wait(client, session_id):
    for _ in range(300):
        if (DatabaseRepository.get_session(session_id) or {}).get("status") in ("completed", "failed"):
            return
        time.sleep(0.1)
    raise AssertionError("The run did not finish")


def test_the_api_keeps_questions_together():
    with TestClient(app) as client:
        first = client.post("/api/v1/agent/run", json={"goal_prompt": "15% of 2400"}).json()
        _wait(client, first["session_id"])
        body = {"goal_prompt": "double it", "conversation_id": first["conversation_id"]}
        second = client.post("/api/v1/agent/run", json=body).json()
        _wait(client, second["session_id"])
        assert second["conversation_id"] == first["conversation_id"]

        record = client.get(f"/api/v1/agent/conversations/{first['conversation_id']}").json()
        assert [turn["goal_prompt"] for turn in record["turns"]] == ["15% of 2400", "double it"]
        answer = next(e for e in record["turns"][1]["events"] if e["event"] == "answer")
        assert answer["items"][0]["headline"] == "720"

        listed = client.get("/api/v1/agent/conversations").json()["conversations"][0]
        assert (listed["id"], listed["title"]) == (first["conversation_id"], "15% of 2400")

        assert client.get("/api/v1/agent/conversations/missing").status_code == 404
        unknown = client.post("/api/v1/agent/run", json={"goal_prompt": "hi", "conversation_id": "missing"})
        assert unknown.status_code == 404


def test_sessions_from_before_conversations_stand_alone():
    DatabaseRepository.create_or_update_session("old-session", "Compute 2 + 2", status="completed")
    assert DatabaseRepository.conversation_session_ids("old-session") == ["old-session"]
