"""
AgentRuntime: The Central Orchestrator (Section 6, 8, 9, 11, 13, 15).

This is the core execution loop that glues together every ML subsystem:
  Goal → goal parser → planner → TaskGraphEngine
  → (per ready task) ToolSelectionModel → ToolArgumentBuilder → TaskExecutor
  → evaluator → Reward → ExperienceReplay → MemorySystem → (if failed) Replanner

This is NOT a LangChain/AutoGen wrapper — it is a custom agentic loop.
Blocking work (model inference, tool execution) runs in worker threads so the
API keeps serving pause/cancel requests and WebSocket streams during a run.
"""

import asyncio
import logging
import uuid
from statistics import mean
from typing import Any, Callable, Dict, List, Optional

from backend.agent.executor.argument_builder import ToolArgumentBuilder
from backend.agent.executor.executor import TaskExecutor
from backend.agent.planner.graph_engine import TaskGraphEngine
from backend.agent.planner.replanner import Replanner
from backend.agent.runtime.services import AgentServices
from backend.agent.state.models import AgentState, Goal, Observation, Task, TaskStatus
from backend.agent.state.state_encoder import StateEncoder
from backend.learning.reward import calculate_reward

logger = logging.getLogger(__name__)


class AgentRuntime:
    """
    The top-level autonomous agent execution loop.
    Instantiate once per session. Call `run(goal_prompt)` to start.
    """

    def __init__(
        self,
        event_callback: Optional[Callable] = None,
        failure_injection: bool = False,
        checkpoint_callback: Optional[Callable[[AgentState, str], None]] = None,
        services: Optional[AgentServices] = None,
    ):
        """
        event_callback: callable(event: dict), sync or async; used to persist/stream events.
        services: shared models and stores. The API passes its process-wide instance;
        standalone callers get a private set.
        """
        self.event_callback = event_callback or (lambda e: None)
        self.checkpoint_callback = checkpoint_callback
        self.failure_injection = failure_injection
        self.current_state: Optional[AgentState] = None
        self.pause_requested = False
        self.cancel_requested = False

        services = services or AgentServices()
        self.registry = services.registry
        self.reliability = services.reliability
        self.goal_model = services.goal_model
        self.planner_model = services.planner_model
        self.tool_selector = services.tool_selector
        self.evaluator = services.evaluator
        self.memory = services.memory
        self.experience = services.experience

        # --- Per-session subsystems ---
        self.executor = TaskExecutor(self.registry, self.reliability)
        self.executor.failure_injection_enabled = failure_injection
        self.argument_builder = ToolArgumentBuilder()
        self.replanner = Replanner()
        self.state_encoder = StateEncoder()

    async def _emit(self, event: dict):
        """Push an event to any connected WebSocket listener."""
        try:
            result = self.event_callback(event)
            if asyncio.iscoroutine(result):
                await result
        except Exception as e:
            # In the API runtime, event persistence and normalized-table updates
            # commit together. Stopping on failure keeps tool intents and results
            # from silently crossing a persistence gap.
            logger.warning(f"Durable event emit failed: {e}")
            raise

    def request_pause(self) -> None:
        self.pause_requested = True
        if self.current_state:
            self.current_state.is_paused = True

    def request_resume(self) -> None:
        self.pause_requested = False
        if self.current_state:
            self.current_state.is_paused = False

    def request_cancel(self) -> None:
        self.cancel_requested = True
        if self.current_state:
            self.current_state.is_cancelled = True

    def _persist_checkpoint(self, state: AgentState, step_name: str) -> None:
        self.state_encoder.persist_snapshot(state, step_name=step_name)
        if self.checkpoint_callback:
            self.checkpoint_callback(state, step_name)

    def _parser_diagnostics(self) -> Dict[str, Any]:
        parser = self.goal_model
        return {
            "model_name": getattr(parser, "model_name", type(parser).__name__),
            "source": getattr(parser, "source", "model"),
            "raw_json_valid": getattr(parser, "last_output_valid", None),
            "raw_schema_valid": getattr(parser, "last_output_schema_valid", None),
            "repaired": getattr(parser, "last_output_repaired", False),
            "postprocessed": getattr(parser, "last_output_postprocessed", False),
            "grounded_fields": getattr(parser, "last_recovered_fields", []),
            "normalized_schema_valid": True,
            "stage": "experimental" if getattr(parser, "source", "model") == "model" else "rule_based",
        }

    async def run(
        self,
        goal_prompt: str,
        session_id: Optional[str] = None,
        resume_state: Optional[AgentState] = None,
    ) -> AgentState:
        """
        Full agentic loop. Returns the final AgentState after completion or exhaustion.
        """
        graph = TaskGraphEngine()
        if resume_state is not None:
            state = resume_state
            state.session_id = session_id or state.session_id
            state.is_paused = self.pause_requested
            state.is_cancelled = self.cancel_requested
            for task in state.tasks.values():
                if task.status == TaskStatus.RUNNING and task.task_id != state.pending_evaluation_task_id:
                    if task.attempts >= task.max_attempts:
                        task.status = TaskStatus.FAILED
                        task.observation = Observation(
                            status="error",
                            output=None,
                            error="The process stopped during the final permitted attempt.",
                            evidence={"recovered_after_restart": True},
                        )
                    else:
                        task.attempt_history.append(
                            {
                                "attempt": task.attempts,
                                "tool": task.selected_tool,
                                "status": "interrupted",
                                "reason": "The process stopped before the task result was checkpointed.",
                            }
                        )
                        task.status = TaskStatus.READY
                        task.selected_tool = None
                graph.add_task(task)
            state.tasks = graph.tasks
            self.current_state = state
            self._persist_checkpoint(state, "resume_initialized")
            await self._emit(
                {
                    "event": "resumed",
                    "session_id": state.session_id,
                    "pending_evaluation_task_id": state.pending_evaluation_task_id,
                }
            )
            pending_id = state.pending_evaluation_task_id
            pending_task = graph.get_task(pending_id) if pending_id else None
            if pending_task and pending_task.observation:
                await self._evaluate_and_resolve(
                    pending_task,
                    graph,
                    state,
                    pending_task.selected_tool or "",
                    pending_task.observation.model_dump(),
                )
            elif pending_id:
                state.pending_evaluation_task_id = None
                if pending_task:
                    pending_task.status = TaskStatus.READY
                self._persist_checkpoint(state, "recovered_missing_observation")
        else:
            await self._emit({"event": "start", "prompt": goal_prompt})

            # ── Phase 1: Parse Goal ──────────────────────────────────────────
            logger.info("Phase 1: Parsing goal...")
            goal_dict = await asyncio.to_thread(self.goal_model.parse_goal, goal_prompt)
            goal = Goal(
                original_prompt=goal_prompt,
                objective=goal_dict.get("objective", goal_prompt),
                entities=goal_dict.get("entities", []),
                constraints=goal_dict.get("constraints", {}),
                required_output=goal_dict.get("required_output", "text summary"),
            )
            await self._emit(
                {
                    "event": "goal_parsed",
                    "goal": goal.model_dump(),
                    "parser_diagnostics": self._parser_diagnostics(),
                }
            )

            # ── Phase 2: Decompose into Tasks (DAG) ──────────────────────────
            logger.info("Phase 2: Decomposing goal into task DAG...")
            planning_state = AgentState(
                session_id=session_id or str(uuid.uuid4()),
                goal=goal,
                available_tools=self.registry.tool_ids(),
            )
            task_list: List[Task] = await asyncio.to_thread(
                self.planner_model.decompose,
                goal,
                self.state_encoder.encode_text(planning_state),
            )
            for task in task_list:
                graph.add_task(task)

            state = AgentState(
                session_id=planning_state.session_id,
                goal=goal,
                tasks=graph.tasks,
                available_tools=self.registry.tool_ids(),
                current_plan=[task.description for task in task_list],
                is_paused=self.pause_requested,
                is_cancelled=self.cancel_requested,
            )
            self.current_state = state
            for task in task_list:
                await self._emit(
                    {
                        "event": "task_created",
                        "task_id": task.task_id,
                        "description": task.description,
                        "status": task.status.value,
                        "max_attempts": task.max_attempts,
                        "dependencies": task.dependencies,
                    }
                )
            self._persist_checkpoint(state, "plan_initialized")
            await self._emit(
                {
                    "event": "dag_built",
                    "task_count": len(task_list),
                    "planner_source": getattr(
                        self.planner_model, "last_source", getattr(self.planner_model, "source", "model")
                    ),
                }
            )

        # ── Phase 3: Main Execution Loop ─────────────────────────────────────
        logger.info("Phase 3: Entering main execution loop...")
        max_loop_iterations = 50  # Safety cap — avoids infinite loops
        iterations = 0

        while graph.has_pending_tasks() and iterations < max_loop_iterations:
            if state.is_cancelled:
                logger.info("Execution cancelled by user.")
                await self._emit({"event": "cancelled", "session_id": state.session_id})
                break

            if state.is_paused and not state.is_cancelled:
                logger.info("Execution paused. Waiting...")
                self._persist_checkpoint(state, "paused")
                await self._emit({"event": "paused", "session_id": state.session_id})
                while state.is_paused and not state.is_cancelled:
                    await asyncio.sleep(0.2)
                if not state.is_cancelled:
                    await self._emit({"event": "resumed", "session_id": state.session_id})

            iterations += 1
            ready_tasks = graph.get_ready_tasks()

            if not ready_tasks:
                logger.warning("No ready tasks but pending tasks remain. Possible deadlock.")
                break

            for task in ready_tasks:
                while state.is_paused and not state.is_cancelled:
                    await asyncio.sleep(0.2)
                if state.is_cancelled:
                    break
                await self._run_task(task, graph, state)

        final_success = sum(1 for t in graph.tasks.values() if t.status == TaskStatus.SUCCESS)
        total = len(graph.tasks)
        self._persist_checkpoint(state, "run_completed")
        for task in graph.tasks.values():
            await self._emit(
                {
                    "event": "task_status_sync",
                    "task_id": task.task_id,
                    "description": task.description,
                    "status": task.status.value,
                    "attempts": task.attempts,
                    "reward": task.reward or 0.0,
                }
            )
        await asyncio.to_thread(self._record_episode, state, final_success, total)
        await self._emit(
            {
                "event": "complete",
                "tasks_succeeded": final_success,
                "tasks_total": total,
                "final_outputs": {
                    task.task_id: task.observation.output
                    for task in graph.tasks.values()
                    if task.status == TaskStatus.SUCCESS and task.observation is not None
                },
            }
        )
        logger.info(f"Agent loop complete: {final_success}/{total} tasks succeeded.")
        return state

    def _record_episode(self, state: AgentState, succeeded: int, total: int) -> None:
        """Store the whole run as one episodic memory entry."""
        rewards = [task.reward for task in state.tasks.values() if task.reward is not None]
        if state.is_cancelled:
            outcome = "cancelled"
        elif total and succeeded == total:
            outcome = "success"
        elif succeeded:
            outcome = "partial"
        else:
            outcome = "failure"
        self.memory.episodic.add(
            goal=state.goal.original_prompt if state.goal else "",
            task_sequence=[task.description for task in state.tasks.values()],
            tools_used=[task.selected_tool for task in state.tasks.values() if task.selected_tool],
            outcome=outcome,
            reward=mean(rewards) if rewards else 0.0,
        )

    def _upstream_outputs(self, task: Task, graph: TaskGraphEngine) -> List[Any]:
        outputs = []
        for dependency_id in task.dependencies:
            dependency = graph.get_task(dependency_id)
            if dependency and dependency.status == TaskStatus.SUCCESS and dependency.observation:
                outputs.append(dependency.observation.output)
        return outputs

    async def _run_task(self, task: Task, graph: TaskGraphEngine, state: AgentState):
        """Executes a single ready task through the full ML pipeline."""
        if task.attempts >= task.max_attempts:
            task.status = TaskStatus.FAILED
            graph.update_task_status(task.task_id, TaskStatus.FAILED)
            self._persist_checkpoint(state, f"task_{task.task_id}_retry_budget_exhausted")
            return
        logger.info(f"Executing task: '{task.description}' (attempt {task.attempts + 1})")

        # ── Step 1: Tool Selection with Memory & Bandit Influence (Section 2.6) ───
        distribution, decision_meta = await asyncio.to_thread(
            self.tool_selector.select_tool_with_metadata,
            task=task,
            registry=self.registry,
            experience_replay=self.experience,
            memory_system=self.memory,
            excluded_tools=task.excluded_tools,
            state=state,
        )
        chosen_tool = next(iter(distribution))  # Highest probability tool
        task.selected_tool = chosen_tool
        state.memory_context = list(decision_meta.get("retrieved_memories", []))

        # ── Step 2: Argument construction (no guessed inputs) ────────────────
        proposal = self.argument_builder.build(chosen_tool, task.description, self._upstream_outputs(task, graph))
        input_args = proposal.args

        await self._emit(
            {
                "event": "tool_selected",
                "task_id": task.task_id,
                "description": task.description,
                "tool": chosen_tool,
                "attempt": task.attempts + 1,
                "input_args": input_args,
                "argument_source": proposal.source,
                "argument_note": proposal.note,
                "distribution": distribution,
                "metadata": decision_meta,  # Section 3.4 Decision Metadata Panel
            }
        )

        # ── Step 3: Execution & Normalized Observation (Section 2.3 & 3.3) ───────
        task.status = TaskStatus.RUNNING
        task.attempts += 1
        self._persist_checkpoint(state, f"task_{task.task_id}_running")
        if input_args is None:
            executed_task = self.executor.record_unbuildable_input(task, proposal.note, proposal.source)
        else:
            executed_task = await asyncio.to_thread(
                self.executor.execute_task,
                task,
                input_args,
                attempt_already_counted=True,
            )

        raw_obs = executed_task.observation
        if raw_obs is None:
            obs_dict = {"status": "unknown", "output": None, "error": None, "execution_time": 0.0}
        elif hasattr(raw_obs, "model_dump"):
            obs_dict = raw_obs.model_dump()
        elif isinstance(raw_obs, dict):
            obs_dict = raw_obs
        else:
            obs_dict = {"status": str(raw_obs), "output": None, "error": None, "execution_time": 0.0}

        execution_status = executed_task.status.value
        state.previous_actions.append(
            {
                "task_id": task.task_id,
                "tool": chosen_tool,
                "status": execution_status,
                "error": obs_dict.get("error"),
            }
        )
        task.status = TaskStatus.RUNNING
        state.pending_evaluation_task_id = task.task_id
        self._persist_checkpoint(state, f"task_{task.task_id}_result_pending_evaluation")

        await self._emit(
            {
                "event": "task_executed",
                "task_id": task.task_id,
                "status": execution_status,
                "attempt": task.attempts,
                "observation": obs_dict,
            }
        )

        await self._evaluate_and_resolve(task, graph, state, chosen_tool, obs_dict)

    async def _evaluate_and_resolve(
        self,
        task: Task,
        graph: TaskGraphEngine,
        state: AgentState,
        chosen_tool: str,
        obs_dict: Dict[str, Any],
    ) -> None:
        """Finish an attempt from its durable observation, including after restart."""

        # ── Step 4: Independent Evaluation ───────────────────────────────────
        evidence = obs_dict.get("evidence") or {}
        uncertain_side_effect = evidence.get("side_effect_status") == "unknown"
        injected_failure = bool(evidence.get("failure_injected"))
        if uncertain_side_effect:
            evaluation = {
                "success_probability": 0.0,
                "quality_score": 0.0,
                "complete": False,
                "failure_reason": "Execution outcome is unknown after restart; retry suppressed to avoid duplicating a side effect.",
                "evaluator": "recovery_guard",
            }
        else:
            evaluation = await asyncio.to_thread(
                self.evaluator.evaluate,
                task,
                chosen_tool,
                obs_dict,
                self.state_encoder.encode_text(state),
            )
        task.evaluation = evaluation
        await self._emit(
            {
                "event": "task_evaluated",
                "task_id": task.task_id,
                "evaluation": evaluation,
            }
        )

        # ── Step 5: Reward, Experience Logging & Semantic Memory Store ─────────
        reward = calculate_reward(evaluation, task.attempts, obs_dict.get("execution_time", 0.0))
        task.reward = reward
        runtime_key = f"{state.session_id}:{task.task_id}:{task.attempts}"

        if injected_failure:
            # A simulated failure says nothing about the tool or task, so it must not
            # train the policy; recording it would bias every later decision.
            await self._emit(
                {
                    "event": "experience_skipped",
                    "task_id": task.task_id,
                    "reason": "failure_injection",
                    "runtime_key": runtime_key,
                }
            )
        else:
            self.experience.record(
                state={"task_desc": task.description, "tool": chosen_tool},
                action=chosen_tool,
                observation=obs_dict,
                reward=reward,
            )
            await asyncio.to_thread(
                self.memory.store_experience,
                task_desc=task.description,
                tool_used=chosen_tool,
                reward=reward,
                observation=obs_dict,
                runtime_key=runtime_key,
            )
            await self._emit(
                {
                    "event": "experience_recorded",
                    "runtime_key": runtime_key,
                    "task_id": task.task_id,
                    "task_desc": task.description,
                    "tool_used": chosen_tool,
                    "reward": reward,
                    "observation": obs_dict,
                }
            )

        # ── Step 6: Status Resolution with Retry / Replanning (Section 2.4) ────
        if evaluation.get("complete", False):
            graph.update_task_status(task.task_id, TaskStatus.SUCCESS)
            # If succeeded after previous failures, record recovery strategy
            if len(task.attempt_history) > 0:
                await asyncio.to_thread(self.replanner.record_recovery_success, task, self.memory)
            # Store successful strategy in semantic memory
            await asyncio.to_thread(
                self.memory.store_strategy,
                task_type=task.description[:50],
                strategy=[chosen_tool],
                success_rate=reward,
                runtime_key=runtime_key,
            )
            await self._emit(
                {
                    "event": "strategy_stored",
                    "task_id": task.task_id,
                    "task_type": task.description[:50],
                    "strategy": [chosen_tool],
                    "success_rate": reward,
                    "runtime_key": runtime_key,
                }
            )
        elif task.attempts < task.max_attempts and not uncertain_side_effect:
            # Replan and retry using Section 2.4 rules
            logger.info(f"Task failed. Replanning... (attempt {task.attempts}/{task.max_attempts})")
            replanned = await asyncio.to_thread(self.replanner.replan, task, state.to_vector_text(), self.memory)
            graph.tasks[task.task_id] = replanned
            state.tasks = graph.tasks
            graph.update_task_status(task.task_id, TaskStatus.READY)
            await self._emit(
                {
                    "event": "replanned",
                    "task_id": task.task_id,
                    "new_description": replanned.description,
                    "recovery_note": replanned.recovery_note,
                    "excluded_tools": replanned.excluded_tools,
                }
            )
            task = replanned
        else:
            logger.error(f"Task exhausted max attempts: {task.task_id}")
            graph.update_task_status(task.task_id, TaskStatus.FAILED)
        state.pending_evaluation_task_id = None
        await self._emit(
            {
                "event": "task_resolved",
                "task_id": task.task_id,
                "description": task.description,
                "status": task.status.value,
                "attempts": task.attempts,
                "reward": reward,
            }
        )
        self._persist_checkpoint(
            state, f"task_{task.task_id}_{'success' if evaluation.get('complete') else 'resolved'}"
        )
