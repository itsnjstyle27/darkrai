"""Reconcile a saved agent checkpoint with the durable tool action ledger."""

from typing import Any, Callable, Dict, Optional

from backend.agent.state.models import AgentState, Observation, TaskStatus


def reconcile_latest_action(
    state: AgentState,
    latest_action: Optional[Dict[str, Any]],
    record_uncertain: Callable[[int, Dict[str, Any]], None],
    record_checkpoint_observation: Optional[Callable[[int, Dict[str, Any]], None]] = None,
) -> Dict[str, bool]:
    """Restore a durable observation or suppress replay for an uncertain action.

    Tool selection is written before invocation. If a process stops after that
    intent but before an observation is durable, the only safe general-purpose
    choice is to record uncertainty and avoid invoking the tool a second time.
    """
    result = {"recovered": False, "uncertain": False}
    if not latest_action:
        return result
    task = state.tasks.get(latest_action["task_id"])
    if task is None:
        return result
    if task.status == TaskStatus.AWAITING_APPROVAL:
        # A "running" checkpoint is saved before any tool call, so this one never started.
        # The runtime asks for approval again.
        return result

    saved_observation = task.observation
    saved_attempt = (
        saved_observation.evidence.get("attempt") if saved_observation and saved_observation.evidence else None
    )
    attempt = int(latest_action.get("attempt", 0))
    action_is_uncheckpointed = (
        attempt > task.attempts or task.status == TaskStatus.RUNNING or state.pending_evaluation_task_id == task.task_id
    )
    if not action_is_uncheckpointed:
        return result

    observation = latest_action.get("observation")
    observation_attempt = (observation.get("evidence") or {}).get("attempt") if observation else None
    if observation and observation_attempt in (None, attempt):
        recovered = observation
    elif saved_observation and saved_attempt == attempt:
        recovered = saved_observation.model_dump()
        if not observation and record_checkpoint_observation:
            record_checkpoint_observation(int(latest_action["action_id"]), recovered)
    else:
        recovered = {
            "status": "error",
            "output": None,
            "error": (
                "Execution stopped before its result was recorded. The outcome may include a completed side effect, "
                "so the action was not replayed."
            ),
            "execution_time": 0.0,
            "evidence": {
                "recovered_after_restart": True,
                "side_effect_status": "unknown",
                "retry_suppressed": True,
                "attempt": attempt,
            },
        }
        record_uncertain(int(latest_action["action_id"]), recovered)
        result["uncertain"] = True

    task.observation = Observation(**recovered)
    task.selected_tool = latest_action.get("tool")
    task.attempts = max(task.attempts, attempt)
    task.status = TaskStatus.RUNNING
    state.pending_evaluation_task_id = task.task_id
    result["recovered"] = True
    return result
