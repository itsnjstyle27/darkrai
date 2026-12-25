import time
from typing import Any, Dict, Iterable, Optional

from backend.agent.state.models import Observation, Task, TaskStatus
from backend.tools.registry import ToolRegistry
from backend.tools.reliability import ToolReliabilityTracker
from backend.tools.schema_validation import validate_json_schema


class TaskExecutor:
    """Runs a task's selected tool, checks its input and output, and records tool reliability."""

    def __init__(
        self,
        tool_registry: ToolRegistry,
        reliability_tracker: Optional[ToolReliabilityTracker] = None,
        granted_permissions: Optional[Iterable[str]] = None,
    ):
        self.tool_registry = tool_registry
        self.reliability = reliability_tracker or ToolReliabilityTracker()
        self.failure_injection_enabled: bool = False
        self.injected_failure_tasks: set = set()
        # None means "grant everything a registered tool declares" (local development).
        self.granted_permissions = set(granted_permissions) if granted_permissions is not None else None

    @staticmethod
    def _fail(task: Task, error: str, evidence: Dict[str, Any], execution_time: float = 0.0) -> Task:
        """Mark an attempt failed without a tool result."""
        task.status = TaskStatus.FAILED
        task.observation = Observation(
            status="error", output=None, error=error, execution_time=execution_time, evidence=evidence
        )
        return task

    def record_unbuildable_input(self, task: Task, reason: str, source: str) -> Task:
        """Fail an attempt whose tool input could not be derived, without running the tool."""
        return self._fail(
            task,
            f"Could not construct input for tool '{task.selected_tool}': {reason}",
            {
                "validation": "argument_construction",
                "argument_source": source,
                "tool_id": task.selected_tool,
                "attempt": task.attempts,
            },
        )

    def execute_task(
        self,
        task: Task,
        input_args: Dict[str, Any],
        simulate_failure: bool = False,
        attempt_already_counted: bool = False,
    ) -> Task:
        """
        Executes a deterministic tool, generates normalized observation,
        validates output consistency, and updates task state.
        """
        if task.status not in (TaskStatus.READY, TaskStatus.RUNNING):
            raise ValueError(f"Task {task.task_id} is not READY or RUNNING (status: {task.status})")

        task.status = TaskStatus.RUNNING
        if not attempt_already_counted:
            task.attempts += 1
        start_time = time.time()

        if not task.selected_tool:
            return self._fail(task, "No tool selected", {"validation": "missing_tool"})

        tool = self.tool_registry.get_tool(task.selected_tool)
        if not tool:
            return self._fail(
                task, f"Tool '{task.selected_tool}' not found in registry", {"validation": "unknown_tool"}
            )

        if self.granted_permissions is not None:
            missing = sorted(set(tool.permissions) - self.granted_permissions)
            if missing:
                return self._fail(
                    task,
                    f"Permission denied: tool '{tool.tool_id}' needs {', '.join(missing)}, "
                    "which this deployment has not granted (DARKRAI_TOOL_PERMISSIONS).",
                    {"validation": "permission", "missing_permissions": missing, "attempt": task.attempts},
                )

        input_errors = validate_json_schema(input_args, tool.input_schema)
        try:
            custom_input_valid = tool.validate_input(**input_args)
        except Exception as exc:
            custom_input_valid = False
            input_errors.append(f"tool-specific validation raised {type(exc).__name__}: {exc}")
        if input_errors or not custom_input_valid:
            message = "; ".join(input_errors) or "Tool-specific input validation failed"
            error = f"Invalid tool input: {message}"
            self.reliability.record_execution(
                task.selected_tool,
                success=False,
                latency_ms=0.0,
                error=error,
                task_type=task.description[:30],
            )
            return self._fail(
                task, error, {"validation": "input_schema", "errors": input_errors, "attempt": task.attempts}
            )

        # Demo mode: fail the first attempt on purpose to show replanning and recovery.
        should_inject = simulate_failure or (
            self.failure_injection_enabled and task.attempts == 1 and task.task_id not in self.injected_failure_tasks
        )
        if should_inject:
            self.injected_failure_tasks.add(task.task_id)
            # Injected failures are a demo device, not evidence about the tool, so
            # they are kept out of the empirical reliability profile.
            return self._fail(
                task,
                "Simulated failure: Tool returned connection timeout / malformed output.",
                {"failure_injected": True, "task_id": task.task_id, "attempt": task.attempts},
                execution_time=time.time() - start_time,
            )

        result = tool.execute(**input_args)
        exec_time = result.execution_time or (time.time() - start_time)

        # A tool can report success with a result nobody can use, so check before trusting it.
        obs_status = result.status
        obs_error = result.error
        evidence: Dict[str, Any] = {
            "tool_id": task.selected_tool,
            "input_keys": list(input_args.keys()),
            "input_schema_valid": True,
            "attempt": task.attempts,
        }

        if obs_status not in {"success", "error"}:
            obs_status = "error"
            obs_error = f"Tool returned unsupported status {result.status!r}; expected 'success' or 'error'."
            evidence["anomaly"] = "invalid_result_status"
        if not isinstance(exec_time, (int, float)) or not 0 <= exec_time < float("inf"):
            obs_status = "error"
            obs_error = "Tool returned an invalid execution time."
            exec_time = max(0.0, time.time() - start_time)
            evidence["anomaly"] = "invalid_execution_time"

        if obs_status == "success":
            out = result.output
            if out is None or out == "" or out == {}:
                obs_status = "error"
                obs_error = "Malformed output: Tool execution reported success but returned empty payload."
                evidence["anomaly"] = "empty_output_on_success"
            elif isinstance(out, dict) and "stdout" in out and not out["stdout"].strip() and not out.get("stderr"):
                obs_status = "error"
                obs_error = "Empty execution: Python code produced no stdout or return value."
                evidence["anomaly"] = "empty_stdout"

        if obs_status == "success" and obs_error:
            obs_status = "error"
            evidence["anomaly"] = "contradictory_status_and_error"

        output_errors = validate_json_schema(result.output, tool.output_schema) if obs_status == "success" else []
        if output_errors:
            obs_status = "error"
            obs_error = "Tool output failed schema validation: " + "; ".join(output_errors)
            evidence["validation"] = "output_schema"
            evidence["output_schema_errors"] = output_errors
        else:
            evidence["output_schema_valid"] = obs_status == "success"

        task.observation = Observation(
            status=obs_status,
            output=result.output if obs_status == "success" else None,
            error=obs_error,
            execution_time=exec_time,
            evidence=evidence,
        )
        task.status = TaskStatus.SUCCESS if obs_status == "success" else TaskStatus.FAILED

        self.reliability.record_execution(
            task.selected_tool,
            success=(obs_status == "success"),
            latency_ms=exec_time * 1000,
            error=obs_error,
            task_type=task.description[:30],
        )

        return task
