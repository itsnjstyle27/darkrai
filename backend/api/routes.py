import asyncio
import json
import logging
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, Body, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from backend.agent.runtime.agent_runtime import AgentRuntime
from backend.agent.runtime.recovery import reconcile_latest_action
from backend.agent.runtime.services import build_registry, get_services
from backend.agent.state.state_encoder import StateEncoder
from backend.database.db import DatabaseRepository
from ml.models.registry import ModelRegistry

logger = logging.getLogger(__name__)
router = APIRouter()

# Active runtime instances for live pause/resume/cancel
_active_runtimes: Dict[str, AgentRuntime] = {}
_active_states: Dict[str, Any] = {}
_session_controls: Dict[str, Dict[str, bool]] = {}
_scheduled_runs: set[str] = set()
_background_tasks: set[asyncio.Task] = set()  # strong refs so runs are not garbage-collected

# Tool metadata is static; the stateful stores and models come from the shared
# services object so the API and every runtime see the same live data.
_registry = build_registry()
_model_registry = ModelRegistry()
DatabaseRepository.sync_model_registry(_model_registry.get_models())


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
            session_id,
            state_payload,
            failure_injection=failure_injection,
        ):
            raise RuntimeError(f"Session {session_id} disappeared while saving a checkpoint")
    return persist


def _finish_background_run(session_id: str, runtime: AgentRuntime) -> None:
    if runtime.current_state is not None:
        _active_states[session_id] = runtime.current_state
    _active_runtimes.pop(session_id, None)
    _session_controls.pop(session_id, None)
    _scheduled_runs.discard(session_id)


@router.post("/agent/run")
async def run_agent(payload: dict = Body(...)):
    """
    Kick off a full agent run for a given goal prompt.
    Supports failure_injection (Section 3.3) for live recovery demonstration.
    """
    goal_prompt = payload.get("goal_prompt", "")
    failure_injection = bool(payload.get("failure_injection", False))
    if not goal_prompt:
        return JSONResponse(status_code=422, content={"error": "goal_prompt is required"})

    session_id = str(uuid.uuid4())

    # Persist session to Database (Section 2.9)
    DatabaseRepository.create_or_update_session(
        session_id=session_id,
        goal_prompt=goal_prompt,
        status="running"
    )
    # Record the accepted request before model initialization. If the process stops
    # before planning finishes, resume can safely restart from the original prompt.
    if not DatabaseRepository.save_session_checkpoint(
        session_id,
        {"phase": "initializing", "session_id": session_id, "goal_prompt": goal_prompt},
        failure_injection=failure_injection,
    ):
        return JSONResponse(status_code=500, content={"error": "Could not persist the new session"})

    _scheduled_runs.add(session_id)

    async def background_run():
        runtime = None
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
            final_state = await runtime.run(goal_prompt, session_id=session_id)
            _active_states[session_id] = final_state
            DatabaseRepository.create_or_update_session(
                session_id=session_id,
                goal_prompt=goal_prompt,
                status="cancelled" if final_state.is_cancelled else "completed",
                final_state=final_state.model_dump(mode="json", exclude={"snapshots"})
            )
        except Exception as e:
            logger.error(f"Error during agent execution: {e}")
            DatabaseRepository.create_or_update_session(
                session_id=session_id,
                goal_prompt=goal_prompt,
                status="interrupted",
            )
        finally:
            if runtime is not None:
                _finish_background_run(session_id, runtime)
            else:
                _scheduled_runs.discard(session_id)

    _spawn(background_run())
    return {
        "session_id": session_id,
        "status": "started",
        "goal": goal_prompt,
        "failure_injection": failure_injection
    }


@router.get("/agent/sessions/{session_id}")
def get_session(session_id: str):
    """Return durable session state and the ordered event history."""
    db_session = DatabaseRepository.get_session(session_id)
    if not db_session:
        return JSONResponse(status_code=404, content={"error": "Session not found"})
    events = [
        {**record["payload"], "sequence": record["sequence"]}
        for record in DatabaseRepository.list_session_events(session_id)
    ]

    return {
        "session_id": session_id,
        "database": db_session,
        "events": events,
    }


@router.get("/agent/history")
def get_history(limit: int = Query(20, ge=1, le=100)):
    """Section 2.9: Query persisted past agent sessions and execution history."""
    return {"sessions": DatabaseRepository.list_sessions(limit=limit)}


@router.post("/agent/pause/{session_id}")
def pause_session(session_id: str):
    """Section 3.8: Pause an active running session."""
    runtime = _active_runtimes.get(session_id)
    session = DatabaseRepository.get_session(session_id)
    if not session:
        return JSONResponse(status_code=404, content={"error": "Session not found"})
    if session.get("status") in ("completed", "cancelled", "failed"):
        return JSONResponse(status_code=409, content={"error": "Session is no longer active"})
    _session_controls.setdefault(session_id, {})["is_paused"] = True
    if runtime:
        runtime.request_pause()
    elif session_id in _active_states:
        _active_states[session_id].is_paused = True
    DatabaseRepository.set_session_control(session_id, is_paused=True)
    return {"session_id": session_id, "status": "paused"}


@router.post("/agent/resume/{session_id}")
def resume_session(session_id: str):
    """Resume a live pause or restore the latest durable checkpoint after restart."""
    runtime = _active_runtimes.get(session_id)
    session = DatabaseRepository.get_session(session_id)
    if not session:
        return JSONResponse(status_code=404, content={"error": "Session not found"})
    if session.get("status") in ("completed", "cancelled", "failed"):
        return JSONResponse(status_code=409, content={"error": "Session is no longer active"})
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
        return JSONResponse(
            status_code=409,
            content={"error": "No resumable checkpoint is available for this session"},
        )
    try:
        checkpoint_state = checkpoint["state"]
        if checkpoint_state.get("phase") == "initializing":
            # No task plan has been committed yet, so there can be no tool side effect
            # to duplicate. Restarting goal parsing from the saved prompt is safe.
            resume_state = None
        else:
            resume_state = StateEncoder.reconstruct_from_snapshot(checkpoint_state)
            latest_action = DatabaseRepository.get_latest_action_for_session(session_id)
            reconcile_latest_action(
                resume_state,
                latest_action,
                DatabaseRepository.record_recovered_uncertain_action,
                DatabaseRepository.record_action_observation,
            )
    except Exception as exc:
        logger.exception("Could not restore checkpoint for session %s", session_id)
        return JSONResponse(status_code=409, content={"error": f"Checkpoint could not be restored: {exc}"})

    _scheduled_runs.add(session_id)
    DatabaseRepository.create_or_update_session(session_id, session["goal_prompt"], status="running")
    failure_injection = bool(checkpoint.get("failure_injection", False))

    async def background_resume():
        resumed_runtime = None
        try:
            services = await asyncio.to_thread(get_services)
            resumed_runtime = AgentRuntime(
                event_callback=_event_collector(session_id),
                failure_injection=failure_injection,
                checkpoint_callback=_checkpoint_callback(session_id, failure_injection),
                services=services,
            )
            _active_runtimes[session_id] = resumed_runtime
            controls = _session_controls.get(session_id, {})
            if controls.get("is_paused"):
                resumed_runtime.request_pause()
            if controls.get("is_cancelled"):
                resumed_runtime.request_cancel()
            await resumed_runtime.run(
                session["goal_prompt"],
                session_id=session_id,
                resume_state=resume_state,
            )
            final_state = resumed_runtime.current_state
            if final_state is not None:
                _active_states[session_id] = final_state
                DatabaseRepository.create_or_update_session(
                    session_id=session_id,
                    goal_prompt=session["goal_prompt"],
                    status="cancelled" if final_state.is_cancelled else "completed",
                    final_state=final_state.model_dump(mode="json", exclude={"snapshots"}),
                )
        except Exception as exc:
            logger.exception("Error resuming session %s: %s", session_id, exc)
            DatabaseRepository.create_or_update_session(
                session_id=session_id,
                goal_prompt=session["goal_prompt"],
                status="interrupted",
            )
        finally:
            if resumed_runtime is not None:
                _finish_background_run(session_id, resumed_runtime)
            else:
                _scheduled_runs.discard(session_id)

    _spawn(background_resume())
    return {
        "session_id": session_id,
        "status": "resuming",
        "checkpoint_version": checkpoint["version"],
        "restarted_from_prompt": resume_state is None,
    }


@router.post("/agent/cancel/{session_id}")
def cancel_session(session_id: str):
    """Section 3.8: Cancel an active session."""
    runtime = _active_runtimes.get(session_id)
    session = DatabaseRepository.get_session(session_id)
    if not session:
        return JSONResponse(status_code=404, content={"error": "Session not found"})
    if session.get("status") in ("completed", "cancelled", "failed"):
        return JSONResponse(status_code=409, content={"error": "Session is no longer active"})
    _session_controls.setdefault(session_id, {})["is_cancelled"] = True
    if runtime:
        runtime.request_cancel()
    elif session_id in _active_states:
        _active_states[session_id].is_cancelled = True
    DatabaseRepository.set_session_control(session_id, is_cancelled=True)
    return {"session_id": session_id, "status": "cancelled"}


@router.post("/agent/feedback")
def submit_feedback(payload: dict = Body(...)):
    """
    Section 3.9 Human Feedback Hook:
    Accepts user feedback (+1 for useful, -1 for not useful) to adjust learning reward.
    """
    session_id = payload.get("session_id", "")
    task_desc = payload.get("task_desc", "General Goal")
    tool_used = payload.get("tool_used", "unknown")
    try:
        feedback = int(payload["feedback"])
    except (KeyError, TypeError, ValueError):
        return JSONResponse(status_code=422, content={"error": "feedback must be +1 or -1"})
    if feedback not in (-1, 1):
        return JSONResponse(status_code=422, content={"error": "feedback must be +1 or -1"})
    comment = payload.get("comment", "")
    if not DatabaseRepository.get_session(session_id):
        return JSONResponse(status_code=404, content={"error": "Session not found"})
    if tool_used not in {tool["tool_id"] for tool in _registry.list_tools()}:
        return JSONResponse(status_code=422, content={"error": "tool_used must identify a registered tool"})

    reward = 1.0 if feedback > 0 else -0.5

    # Record to DB and Experience Replay
    services = get_services()
    DatabaseRepository.record_user_feedback(task_desc, tool_used, feedback, reward)
    services.experience.record(
        state={"task_desc": task_desc, "feedback_comment": comment},
        action=tool_used,
        observation={"user_feedback": feedback, "comment": comment},
        reward=reward
    )
    services.memory.store_experience(
        task_desc=task_desc,
        tool_used=tool_used,
        reward=reward,
        observation={"user_feedback": feedback, "comment": comment},
    )
    return {"status": "feedback_recorded", "reward_adjustment": reward}


@router.websocket("/agent/sessions/{session_id}/stream")
async def stream_session(websocket: WebSocket, session_id: str):
    """
    WebSocket endpoint streaming live agent execution events, DAG states, and decision metadata.
    """
    await websocket.accept()
    sent_sequence = 0
    try:
        while True:
            event_records = DatabaseRepository.list_session_events(session_id, after_sequence=sent_sequence)
            for record in event_records:
                await websocket.send_json({**record["payload"], "sequence": record["sequence"]})
                sent_sequence = record["sequence"]

            # Check if execution completed in database
            db_session = DatabaseRepository.get_session(session_id)
            if not db_session:
                await websocket.send_json({"event": "stream_end", "final_status": "not_found"})
                break
            if db_session.get("status") in ("completed", "cancelled", "failed", "interrupted"):
                await websocket.send_json({"event": "stream_end", "final_status": db_session.get("status")})
                break

            await asyncio.sleep(0.3)
    except WebSocketDisconnect:
        pass


@router.get("/tools")
def get_tools():
    """List registered tools with schema definitions."""
    return _registry.list_tools()


@router.get("/tools/reliability")
def get_tool_reliability():
    """Section 3.7: Tool Reliability Profiles (latency, success rates, failure history)."""
    return get_services().reliability.get_profiles()


@router.get("/learning/metrics")
def get_learning_metrics():
    """Section 3.1: Learning progress and tool utilization metrics."""
    return DatabaseRepository.learning_metrics()


@router.get("/learning/history")
def get_learning_history(days: int = Query(30, ge=7, le=365)):
    """Persisted daily trend series for reward, success rate, and experience volume."""
    return {"days": DatabaseRepository.learning_history(days)}


@router.get("/learning/persistence")
def get_persistence_metrics():
    """Counts for the normalized execution records backing the dashboard."""
    return DatabaseRepository.persistence_counts()


@router.get("/memory/strategies")
def get_strategies():
    """Return stored strategies from semantic memory."""
    return {"strategies": get_services().memory.strategy.documents}


@router.get("/memory/experiences")
def get_memory_experiences(query: Optional[str] = None, top_k: int = Query(10, ge=1, le=50)):
    """
    Section 3.2 Memory Explorer:
    Inspect recent episodic experiences and semantic vector similarities.
    """
    memory = get_services().memory
    if query:
        matches = memory.retrieve_relevant_experiences(query, top_k=top_k)
        return {"query": query, "matches": matches}
    return {
        "episodic": memory.episodic.experiences[-20:],
        "semantic_count": len(memory.semantic.documents),
        "strategy_count": len(memory.strategy.documents),
        "audit_log": memory.memory_audit_log[-10:],
    }


@router.get("/models/registry")
def get_model_registry():
    """Section 3.5: Model Registry versions, hyperparameters, and evaluation metrics."""
    DatabaseRepository.sync_model_registry(_model_registry.get_models())
    return _model_registry.get_models()


@router.get("/experiments/benchmark/latest")
def get_latest_benchmark():
    """Return the most recent measured baseline-vs-learned experiment report."""
    report_path = Path(__file__).resolve().parents[2] / "experiments" / "benchmark_report.json"
    if not report_path.exists():
        return {"status": "not_run", "message": "Run python experiments/benchmark.py to generate measurements."}
    try:
        with report_path.open("r", encoding="utf-8") as stream:
            report = json.load(stream)
        if not isinstance(report, dict):
            raise ValueError("benchmark report must be a JSON object")
        return report
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.exception("Could not read benchmark report")
        return JSONResponse(status_code=500, content={"status": "unavailable", "error": str(exc)})

