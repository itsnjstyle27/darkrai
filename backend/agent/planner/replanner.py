import logging
import re
from datetime import UTC, datetime

from backend.agent.state.models import Task, TaskStatus

logger = logging.getLogger(__name__)


class Replanner:
    """
    When evaluation reports failure or incompleteness, generates an alternative strategy
    using failure reason, prior attempts, state, available tools, and relevant memory.
    Prevents endless repetition via strategy diversity and tool exclusion.
    """

    def replan(self, failed_task: Task, memory_system=None) -> Task:
        logger.info(f"Replanning for failed task: {failed_task.task_id} (attempts: {failed_task.attempts})")

        # 1. Extract error details
        obs = failed_task.observation
        if obs is None:
            obs_error = "unknown failure"
        elif hasattr(obs, "error"):
            obs_error = obs.error or "unknown failure"
        elif isinstance(obs, dict):
            obs_error = obs.get("error", "unknown failure")
        else:
            obs_error = str(obs)

        # 2. Track attempt history
        failed_task.attempt_history.append(
            {
                "attempt": failed_task.attempts,
                "tool": failed_task.selected_tool,
                "error": obs_error,
                "timestamp": datetime.now(UTC).isoformat(),
            }
        )

        # 3. Strategy diversity: a tool that failed for task-specific reasons is excluded so the
        #    selector routes elsewhere. A transient failure (timeout, rate limit, dropped
        #    connection) says nothing about fit, so the same tool may be retried.
        evidence = (getattr(obs, "evidence", None) or {}) if obs is not None else {}
        transient = bool(evidence.get("failure_injected")) or bool(
            re.search(r"timed? ?out|timeout|rate limit|429|connection|temporarily", obs_error, re.IGNORECASE)
        )
        excluded = list(failed_task.excluded_tools)
        if not transient and failed_task.selected_tool and failed_task.selected_tool not in excluded:
            excluded.append(failed_task.selected_tool)

        # 4. Check for stored recovery strategies in memory
        known_recovery_strategy = ""
        if memory_system and hasattr(memory_system, "strategy"):
            try:
                matches = memory_system.strategy.search(failed_task.description, top_k=1)
                if matches and matches[0].get("metadata", {}).get("strategy"):
                    alt_tools = matches[0]["metadata"]["strategy"]
                    known_recovery_strategy = f" Known recovery suggests: {', '.join(alt_tools)}."
            except Exception as e:
                logger.warning(f"Strategy memory lookup failed: {e}")

        # 5. Record the recovery rationale beside (not inside) the task description
        if transient:
            recovery_note = (
                f"Previous attempt with '{failed_task.selected_tool}' hit a transient failure: {obs_error}. "
                "Retrying; the same tool remains eligible."
            )
        else:
            recovery_note = (
                f"Previous attempt with '{failed_task.selected_tool}' failed: {obs_error}. "
                f"Do not reuse {failed_task.selected_tool}. Try alternative approach.{known_recovery_strategy}"
            )

        new_task = Task(
            task_id=failed_task.task_id,
            description=failed_task.description,
            recovery_note=recovery_note,
            dependencies=failed_task.dependencies,
            attempts=failed_task.attempts,
            max_attempts=failed_task.max_attempts,
            attempt_history=failed_task.attempt_history,
            excluded_tools=excluded,
            understanding=failed_task.understanding,
        )
        new_task.selected_tool = None
        new_task.status = TaskStatus.READY
        return new_task

    def record_recovery_success(self, task: Task, memory_system=None):
        """Stores a successful recovery trajectory into strategy memory."""
        if not memory_system or len(task.attempt_history) == 0:
            return
        recovery_tool = task.selected_tool
        failed_tools = [h["tool"] for h in task.attempt_history if h.get("tool")]
        logger.info(f"Storing recovery strategy: {failed_tools} -> {recovery_tool}")
        memory_system.store_strategy(
            task_type=f"recovery:{task.description[:40]}",
            strategy=[recovery_tool],
            success_rate=task.reward or 1.0,
        )
