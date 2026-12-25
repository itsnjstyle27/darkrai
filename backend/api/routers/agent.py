"""Agent sessions: start, observe (REST + WebSocket), control, approve, and rate runs."""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from backend.agent.runtime.agent_runtime import AgentRuntime
from backend.agent.runtime.recovery import reconcile_latest_action
from backend.agent.runtime.services import get_services
from backend.agent.state.state_encoder import StateEncoder
from backend.agent.understanding.suggestions import suggest
from backend.api.deps import limit_runs, websocket_authorized
from backend.api.schemas import (
    ApprovalRequest,
    ClarificationRequest,
    ControlResponse,
    FeedbackRequest,
    RunRequest,
    RunResponse,
)
from backend.database.db import DatabaseRepository

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/agent", tags=["agent"])

TERMINAL_STATUSES = ("completed", "cancelled", "failed")
MAX_TURNS = 50  # the latest questions of a conversation that are sent to the interface

# Live runtimes for pause/resume/cancel/approval; durable state lives in the database.
_active_runtimes: Dict[str, AgentRuntime] = {}
# Pause/cancel requests that arrive after a run is scheduled but before its runtime exists.
_session_controls: Dict[str, Dict[str, bool]] = {}
_scheduled_runs: set[str] = set()
_background_tasks: set[asyncio.Task] = set()  # strong refs so runs are not garbage-collected


def _error(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


def _spawn(coroutine) -> None:
    task = asyncio.create_task(coroutine)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


def _event_collector(session_id: str):
    def collect(event: dict):
        DatabaseRepository.append_session_event(session_id, event)

    return collect


def _checkpoint_callback(session_id: str, failure_injection: bool):
    def persist(state, _step_name: str):
        state_payload = state.model_dump(mode="json", exclude={"snapshots"})
        if not DatabaseRepository.save_session_checkpoint(
            session_id, state_payload, failure_injection=failure_injection
        ):
            raise RuntimeError(f"Session {session_id} disappeared while saving a checkpoint")

    return persist


async def _execute(session_id: str, goal_prompt: str, failure_injection: bool, resume_state=None) -> None:
    try:
        services = await asyncio.to_thread(get_services)
        runtime = AgentRuntime(
            event_callback=_event_collector(session_id),
            failure_injection=failure_injection,
            checkpoint_callback=_checkpoint_callback(session_id, failure_injection),
            services=services,
        )
        _active_runtimes[session_id] = runtime
        controls = _session_controls.get(session_id, {})
        if controls.get("is_paused"):
            runtime.request_pause()
        if controls.get("is_cancelled"):
            runtime.request_cancel()
        session = await asyncio.to_thread(DatabaseRepository.get_session, session_id) or {}
        conversation = await asyncio.to_thread(
            DatabaseRepository.conversation_context, session.get("conversation_id") or session_id
        )
        final_state = await runtime.run(
            goal_prompt, session_id=session_id, resume_state=resume_state, conversation=conversation
        )
        DatabaseRepository.create_or_update_session(
            session_id=session_id,
            goal_prompt=goal_prompt,
            status="cancelled" if final_state.is_cancelled else "completed",
            final_state=final_state.model_dump(mode="json", exclude={"snapshots"}),
        )
    except Exception:
        logger.exception("Agent run failed for session %s", session_id)
        DatabaseRepository.create_or_update_session(
            session_id=session_id, goal_prompt=goal_prompt, status="interrupted"
        )
    finally:
        _active_runtimes.pop(session_id, None)
        _session_controls.pop(session_id, None)
        _scheduled_runs.discard(session_id)


@router.post("/run", response_model=RunResponse, dependencies=[Depends(limit_runs)])
async def run_agent(request: RunRequest):
    """Start an agent run in the background and return its session id."""
    goal_prompt = request.goal_prompt.strip()
    session_id = str(uuid.uuid4())
    if request.conversation_id and not DatabaseRepository.conversation_session_ids(request.conversation_id):
        return _error(404, "Conversation not found")
    conversation_id = request.conversation_id or session_id
    DatabaseRepository.create_or_update_session(
        session_id=session_id, goal_prompt=goal_prompt, status="running", conversation_id=conversation_id
    )
    # Record the accepted request before model initialization. If the process stops
    # before planning finishes, resume can safely restart from the original prompt.
    if not DatabaseRepository.save_session_checkpoint(
        session_id,
        {"phase": "initializing", "session_id": session_id, "goal_prompt": goal_prompt},
        failure_injection=request.failure_injection,
    ):
        return _error(500, "Could not persist the new session")
    _scheduled_runs.add(session_id)
    _spawn(_execute(session_id, goal_prompt, request.failure_injection))
    return RunResponse(
        session_id=session_id,
        conversation_id=conversation_id,
        status="started",
        goal=goal_prompt,
        failure_injection=request.failure_injection,
    )


def _events(session_id: str) -> List[Dict[str, Any]]:
    return [
        {**record["payload"], "sequence": record["sequence"]}
        for record in DatabaseRepository.list_session_events(session_id)
    ]


@router.get("/sessions/{session_id}")
def get_session(session_id: str):
    """Durable session state and the ordered event history."""
    db_session = DatabaseRepository.get_session(session_id)
    if not db_session:
        return _error(404, "Session not found")
    return {"session_id": session_id, "database": db_session, "events": _events(session_id)}


@router.get("/conversations")
def list_conversations(limit: int = Query(30, ge=1, le=100)):
    """Past conversations, most recently used first."""
    return {"conversations": DatabaseRepository.list_conversations(limit=limit)}


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str):
    """Every question of a conversation with its events, oldest first."""
    turns = []
    for session_id in DatabaseRepository.conversation_session_ids(conversation_id)[-MAX_TURNS:]:
        session = DatabaseRepository.get_session(session_id) or {}
        turns.append(
            {
                "session_id": session_id,
                "goal_prompt": session.get("goal_prompt", ""),
                "status": session.get("status", ""),
                "events": _events(session_id),
            }
        )
    if not turns:
        return _error(404, "Conversation not found")
    return {"id": conversation_id, "turns": turns}


@router.get("/suggestions")
def get_suggestions():
    """Questions to start with, built from the uploaded files and checked to be answerable."""
    store = get_services().documents
    datasets, documents = store.catalog()
    return {"suggestions": suggest(datasets, store, limit=6), "datasets": list(datasets), "documents": documents}


@router.get("/history")
def get_history(limit: int = Query(20, ge=1, le=100)):
    """Persisted past sessions, most recently updated first."""
    return {"sessions": DatabaseRepository.list_sessions(limit=limit)}


@router.post("/pause/{session_id}", response_model=ControlResponse)
def pause_session(session_id: str):
    session = DatabaseRepository.get_session(session_id)
    if not session:
        return _error(404, "Session not found")
    if session.get("status") in TERMINAL_STATUSES:
        return _error(409, "Session is no longer active")
    if session_id in _scheduled_runs:
        _session_controls.setdefault(session_id, {})["is_paused"] = True
    runtime = _active_runtimes.get(session_id)
    if runtime:
        runtime.request_pause()
    DatabaseRepository.set_session_control(session_id, is_paused=True)
    return ControlResponse(session_id=session_id, status="paused")


@router.post("/resume/{session_id}")
async def resume_session(session_id: str):
    """Resume a live pause, or restore the latest durable checkpoint after a restart.

    Async because restoring a checkpoint starts a background task, which needs the event loop.
    """
    session = DatabaseRepository.get_session(session_id)
    if not session:
        return _error(404, "Session not found")
    if session.get("status") in TERMINAL_STATUSES:
        return _error(409, "Session is no longer active")
    runtime = _active_runtimes.get(session_id)
    if runtime:
        _session_controls.setdefault(session_id, {})["is_paused"] = False
        runtime.request_resume()
        DatabaseRepository.set_session_control(session_id, is_paused=False)
        return {"session_id": session_id, "status": "resumed"}
    if session_id in _scheduled_runs:
        _session_controls.setdefault(session_id, {})["is_paused"] = False
        DatabaseRepository.set_session_control(session_id, is_paused=False)
        return {"session_id": session_id, "status": "resuming"}

    checkpoint = DatabaseRepository.get_session_checkpoint(session_id)
    if not checkpoint:
        return _error(409, "No resumable checkpoint is available for this session")
    try:
        checkpoint_state = checkpoint["state"]
        if checkpoint_state.get("phase") == "initializing":
            # No task plan was committed, so no tool side effect can be duplicated.
            resume_state = None
        else:
            resume_state = StateEncoder.reconstruct_from_snapshot(checkpoint_state)
            reconcile_latest_action(
                resume_state,
                DatabaseRepository.get_latest_action_for_session(session_id),
                DatabaseRepository.record_recovered_uncertain_action,
                DatabaseRepository.record_action_observation,
            )
    except Exception as exc:
        logger.exception("Could not restore checkpoint for session %s", session_id)
        return _error(409, f"Checkpoint could not be restored: {exc}")

    _scheduled_runs.add(session_id)
    DatabaseRepository.set_session_control(session_id, is_paused=False)
    _spawn(_execute(session_id, session["goal_prompt"], bool(checkpoint.get("failure_injection")), resume_state))
    return {
        "session_id": session_id,
        "status": "resuming",
        "checkpoint_version": checkpoint["version"],
        "restarted_from_prompt": resume_state is None,
    }


@router.post("/cancel/{session_id}", response_model=ControlResponse)
def cancel_session(session_id: str):
    session = DatabaseRepository.get_session(session_id)
    if not session:
        return _error(404, "Session not found")
    if session.get("status") in TERMINAL_STATUSES:
        return _error(409, "Session is no longer active")
    if session_id in _scheduled_runs:
        _session_controls.setdefault(session_id, {})["is_cancelled"] = True
    runtime = _active_runtimes.get(session_id)
    if runtime:
        runtime.request_cancel()
    DatabaseRepository.set_session_control(session_id, is_cancelled=True)
    return ControlResponse(session_id=session_id, status="cancelled")


@router.post("/sessions/{session_id}/approvals/{task_id}")
def resolve_approval(session_id: str, task_id: str, request: ApprovalRequest):
    """Approve or reject a side-effecting tool call that is waiting for a human."""
    runtime = _active_runtimes.get(session_id)
    if runtime is None:
        return _error(404, "No active run for this session")
    if not runtime.resolve_approval(task_id, request.approved, request.note):
        return _error(409, "This task is not waiting for approval")
    return {"session_id": session_id, "task_id": task_id, "approved": request.approved}


@router.post("/sessions/{session_id}/clarifications/{task_id}")
def resolve_clarification(session_id: str, task_id: str, request: ClarificationRequest):
    """Answer a clarifying question (choose an offered option, or null for none of them)."""
    runtime = _active_runtimes.get(session_id)
    if runtime is None:
        return _error(404, "No active run for this session")
    if not runtime.resolve_clarification(task_id, request.choice):
        return _error(409, "This task is not waiting for a clarification")
    return {"session_id": session_id, "task_id": task_id, "choice": request.choice}


@router.post("/feedback")
def submit_feedback(request: FeedbackRequest):
    """Human feedback (+1 useful / -1 not useful) recorded as an extra reward signal."""
    services = get_services()
    if not DatabaseRepository.get_session(request.session_id):
        return _error(404, "Session not found")
    if request.tool_used not in services.registry.tool_ids():
        return _error(422, "tool_used must identify a registered tool")
    reward = 1.0 if request.feedback > 0 else -0.5
    observation = {"user_feedback": request.feedback, "comment": request.comment}
    DatabaseRepository.record_user_feedback(request.task_desc, request.tool_used, request.feedback, reward)
    services.experience.record(
        state={"task_desc": request.task_desc, "feedback_comment": request.comment},
        action=request.tool_used,
        observation=observation,
        reward=reward,
    )
    services.memory.store_experience(
        task_desc=request.task_desc, tool_used=request.tool_used, reward=reward, observation=observation
    )
    return {"status": "feedback_recorded", "reward_adjustment": reward}


@router.websocket("/sessions/{session_id}/stream")
async def stream_session(websocket: WebSocket, session_id: str, authorized: bool = Depends(websocket_authorized)):
    """Stream durable events for a session as they are committed."""
    if not authorized:
        return
    await websocket.accept()
    sent_sequence = 0
    try:
        while True:
            for record in DatabaseRepository.list_session_events(session_id, after_sequence=sent_sequence):
                await websocket.send_json({**record["payload"], "sequence": record["sequence"]})
                sent_sequence = record["sequence"]
            db_session = DatabaseRepository.get_session(session_id)
            if not db_session:
                await websocket.send_json({"event": "stream_end", "final_status": "not_found"})
                break
            if db_session.get("status") in (*TERMINAL_STATUSES, "interrupted"):
                await websocket.send_json({"event": "stream_end", "final_status": db_session.get("status")})
                break
            await asyncio.sleep(0.3)
    except WebSocketDisconnect:
        pass
