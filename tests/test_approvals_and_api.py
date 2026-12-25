"""Human approval gate, document/policy/system endpoints, auth, and rate limiting."""

import asyncio
import time

import pytest
from fastapi.testclient import TestClient

from backend.agent.runtime.agent_runtime import AgentRuntime
from backend.agent.runtime.services import AgentServices
from backend.api.deps import RateLimiter
from backend.api.main import app
from backend.api.routers import agent as agent_router
from backend.database.db import DatabaseRepository
from backend.documents.store import DocumentStore
from backend.learning.experience import ExperienceReplay
from backend.memory.memory import MemorySystem
from backend.tools.reliability import ToolReliabilityTracker
from ml.policy.bandit import LinUCBPolicy

client = TestClient(app)


@pytest.fixture
def make_services(tmp_path):
    def build(approval_policy):
        return AgentServices(
            experience=ExperienceReplay(filepath=str(tmp_path / "exp.json")),
            memory=MemorySystem(base_dir=str(tmp_path / "memory")),
            reliability=ToolReliabilityTracker(filepath=str(tmp_path / "rel.json")),
            documents=DocumentStore(base_dir=str(tmp_path / "docs")),
            policy=LinUCBPolicy(persist=False),
            llm=None,
            approval_policy=approval_policy,
        )

    return build


async def _run_with_decision(runtime, prompt, approve: bool, events):
    run = asyncio.create_task(runtime.run(prompt))
    for _ in range(300):
        request = next((e for e in events if e["event"] == "approval_required"), None)
        if request:
            assert runtime.resolve_approval(request["task_id"], approve, "reviewed in test")
            break
        await asyncio.sleep(0.05)
    return await run


@pytest.mark.parametrize("approve", [True, False])
def test_report_writer_waits_for_human_approval(make_services, approve):
    services = make_services("manual")
    events = []
    runtime = AgentRuntime(event_callback=events.append, services=services)
    asyncio.run(_run_with_decision(runtime, "Calculate 2 + 3 and save a report of the result", approve, events))
    request = next(e for e in events if e["event"] == "approval_required")
    assert request["tool"] == "report_writer" and "5" in request["input_args"]["content"]
    resolved = next(e for e in events if e["event"] == "approval_resolved")
    assert resolved["approved"] is approve
    complete = next(e for e in events if e["event"] == "complete")
    assert complete["tasks_succeeded"] == (2 if approve else 1)
    rejection_learned = any(e["event"] == "policy_updated" and e["tool"] == "report_writer" for e in events)
    assert rejection_learned is approve  # a human "no" is not evidence about tool quality


def test_documents_endpoints_upload_search_delete():
    content = b"# Policies\n\n## Refunds\n\nRefunds are processed within 7 business days."
    uploaded = client.post("/api/v1/documents", files={"file": ("policies.md", content, "text/markdown")})
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()["id"]
    listed = client.get("/api/v1/documents", params={"kind": "document"}).json()["documents"]
    assert any(d["id"] == document_id for d in listed)
    matches = client.get("/api/v1/documents/search", params={"q": "how long do refunds take"}).json()["matches"]
    assert "7 business days" in matches[0]["text"]
    assert client.delete(f"/api/v1/documents/{document_id}").status_code == 200
    assert client.delete(f"/api/v1/documents/{document_id}").status_code == 404
    rejected = client.post("/api/v1/documents", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert rejected.status_code == 422


def test_system_status_and_policy_endpoints():
    status = client.get("/api/v1/system/status").json()
    assert status["components"]["policy"] == "contextual_bandit"
    assert status["components"]["approval_policy"] == "auto"
    assert "report_writer" in status["components"]["tools"]
    policy = client.get("/api/v1/policy").json()
    assert policy["policy"] == "contextual_bandit"
    assert client.get("/health").json() == {"status": "ok"}


def test_handwritten_evaluation_endpoint_labels_blind_runs():
    report = client.get("/api/v1/experiments/e2e/handwritten").json()
    assert report["status"] == "completed"
    stages = {(run["set"], run["stage"]): run for run in report["runs"]}
    # Only runs of code that was not changed in response to the prompt set count as blind.
    assert stages[("set_2", "after_fixes")]["blind"] is True
    assert stages[("set_2", "current")]["blind"] is False
    assert "false_success_rate" in stages[("set_1", "before_fixes")]["summary"]
    assert stages[("set_4", "before_redesign")]["blind"] is stages[("set_4", "after_redesign")]["blind"] is True
    assert stages[("set_5", "first_run")]["blind"] is True
    assert stages[("set_4", "current")]["blind"] is stages[("set_5", "current")]["blind"] is False
    assert set(report["current_tasks"]) == {"set_1", "set_2", "set_4", "set_5"}


def test_language_comparison_endpoint_lists_systems_and_suites():
    report = client.get("/api/v1/experiments/language").json()
    assert {s["id"] for s in report["systems"]} >= {"rules", "model", "hybrid", "llm"}
    assert next(s for s in report["suites"] if s["id"] == "set_3_blind")["blind"] is True
    assert next(s for s in report["suites"] if s["id"] == "set_3")["blind"] is False
    # The rules baseline on set 3 was recorded before the model existed, and only appears as blind.
    blind = report["results"].get("set_3_blind", {})
    assert "rules_before" in blind and "hybrid" in blind
    assert "rules_before" not in report["results"].get("set_3", {})


def test_run_request_validation():
    assert client.post("/api/v1/agent/run", json={"goal_prompt": ""}).status_code == 422
    assert client.post("/api/v1/agent/approvals", json={}).status_code in (404, 405)


def test_api_key_is_enforced_when_configured(monkeypatch):
    monkeypatch.setenv("DARKRAI_API_KEY", "s3cret")
    assert client.get("/api/v1/tools").status_code == 401
    assert client.get("/api/v1/tools", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/v1/tools", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200  # liveness stays open


def test_rate_limiter_rejects_bursts():
    limiter = RateLimiter(limit_per_minute=2)
    limiter.check("1.2.3.4")
    limiter.check("1.2.3.4")
    with pytest.raises(Exception) as error:
        limiter.check("1.2.3.4")
    assert error.value.status_code == 429
    limiter.check("5.6.7.8")  # other clients unaffected


def test_security_headers_present():
    response = client.get("/health")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"


def test_resuming_an_interrupted_session_does_not_pause_again(monkeypatch):
    session_id = "interrupted-then-paused"
    DatabaseRepository.create_or_update_session(session_id, "Compute 2 plus 2", status="interrupted")
    DatabaseRepository.save_session_checkpoint(
        session_id, {"phase": "initializing", "session_id": session_id}, status="interrupted"
    )
    pauses = []
    monkeypatch.setattr(agent_router.AgentRuntime, "request_pause", lambda self: pauses.append(session_id))

    with TestClient(app) as live:
        assert live.post(f"/api/v1/agent/pause/{session_id}").json()["status"] == "paused"
        assert live.post(f"/api/v1/agent/resume/{session_id}").json()["status"] == "resuming"
        deadline = time.monotonic() + 60
        while DatabaseRepository.get_session(session_id)["status"] == "running" and time.monotonic() < deadline:
            time.sleep(0.05)
    assert DatabaseRepository.get_session(session_id)["status"] == "completed"
    assert pauses == []
    assert session_id not in agent_router._session_controls
