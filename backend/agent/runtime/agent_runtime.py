"""
AgentRuntime: the central orchestrator.

    Goal → goal parser → planner → TaskGraphEngine (DAG)
      → per READY task: tool policy → argument builder → [approval gate]
        → executor (normalized observation) → [code self-repair]
        → independent evaluator → reward → policy update / replay / memory
        → (on failure) replanner
      → answer synthesizer

This is a custom agent loop, not a framework wrapper. Blocking work (model
inference, tool execution) runs in worker threads so the API keeps serving
pause/cancel/approval requests and live streams during a run. Every event is
timestamped; OpenTelemetry spans wrap the run, planning, and each attempt
(no-ops unless an OpenTelemetry SDK is configured).
"""

import asyncio
import logging
import time
import uuid
from statistics import mean
from typing import Any, Callable, Dict, List, Optional, Tuple

from opentelemetry import trace

from backend.agent.executor.argument_builder import (
    ANSWERING_TOOLS,
    ArgumentProposal,
    BuildContext,
    _upstream_numbers,
)
from backend.agent.executor.executor import TaskExecutor
from backend.agent.planner.graph_engine import TaskGraphEngine
from backend.agent.planner.replanner import Replanner
from backend.agent.runtime.services import AgentServices
from backend.agent.state.models import AgentState, Goal, Observation, Task, TaskStatus
from backend.agent.state.state_encoder import StateEncoder
from backend.agent.understanding import dialogue, smalltalk
from backend.agent.understanding.answers import build_answer, explain_failure, worked_out
from backend.agent.understanding.router import Understanding, split_questions
from backend.agent.understanding.suggestions import suggest
from backend.agent.understanding.table_question import NO_SINGLE_FILE
from backend.documents.relevance import closest_passage
from backend.learning.reward import calculate_reward
from backend.llm.grounding import ungrounded_input
from backend.llm.structured import CURRENT_METER, UsageMeter

logger = logging.getLogger(__name__)
tracer = trace.get_tracer("darkrai.runtime")

MAX_CODE_REPAIRS = 2
MAX_CLARIFICATIONS = 2  # e.g. a misspelled column, then a vague "best"
APPROVAL_TIMEOUT_S = 15 * 60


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
        clarification_handler: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None,
    ):
        """
        event_callback: callable(event: dict), sync or async; used to persist/stream events.
        clarification_handler: answers clarifying questions programmatically (returns an
        option or None); without it the services' clarification policy applies.
        services: shared models and stores. The API passes its process-wide instance;
        standalone callers get a private set.
        """
        self.event_callback = event_callback or (lambda e: None)
        self.checkpoint_callback = checkpoint_callback
        self.failure_injection = failure_injection
        self.current_state: Optional[AgentState] = None
        self.pause_requested = False
        self.cancel_requested = False
        self.approval_decisions: Dict[str, Tuple[bool, str]] = {}
        self.clarification_answers: Dict[str, Optional[str]] = {}
        # Answers clarifying questions without a human (evaluation harness); None means use the policy.
        self.clarification_handler = clarification_handler

        services = services or AgentServices()
        self.services = services
        self.registry = services.registry
        self.reliability = services.reliability
        self.goal_model = services.goal_model
        self.planner_model = services.planner_model
        self.tool_selector = services.tool_selector
        self.evaluator = services.evaluator
        self.memory = services.memory
        self.experience = services.experience
        self.argument_builder = services.argument_builder
        self.synthesizer = services.synthesizer
        self.approval_policy = services.approval_policy

        # --- Per-session subsystems ---
        self.executor = TaskExecutor(self.registry, self.reliability, services.granted_permissions)
        self.executor.failure_injection_enabled = failure_injection
        self.replanner = Replanner()
        self.state_encoder = StateEncoder()
        self.meter = UsageMeter()
        self.build_context = BuildContext()
        self.document_names: List[str] = []
        self._pending_policy_updates: Dict[str, Tuple[str, List[float]]] = {}

    async def _emit(self, event: dict):
        """Persist/stream one event. Failures stop the run (see below)."""
        event.setdefault("ts", round(time.time(), 3))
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

    # ── Session controls ────────────────────────────────────────────────────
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

    def resolve_approval(self, task_id: str, approved: bool, note: str = "") -> bool:
        """Record a human decision for a task waiting on approval. Thread-safe (dict write)."""
        state = self.current_state
        task = state.tasks.get(task_id) if state else None
        if task is None or task.status != TaskStatus.AWAITING_APPROVAL:
            return False
        self.approval_decisions[task_id] = (approved, note)
        return True

    def resolve_clarification(self, task_id: str, choice: Optional[str]) -> bool:
        """Record the user's answer (an offered option, or None for "none of these")."""
        state = self.current_state
        task = state.tasks.get(task_id) if state else None
        if task is None or task.status != TaskStatus.AWAITING_CLARIFICATION:
            return False
        self.clarification_answers[task_id] = choice
        return True

    def _persist_checkpoint(self, state: AgentState, step_name: str) -> None:
        self.state_encoder.persist_snapshot(state, step_name=step_name)
        if self.checkpoint_callback:
            self.checkpoint_callback(state, step_name)

    def _parser_diagnostics(self) -> Dict[str, Any]:
        parser = self.goal_model
        source = getattr(parser, "source", "model")
        return {
            "model_name": getattr(parser, "model_name", type(parser).__name__),
            "source": source,
            "raw_json_valid": getattr(parser, "last_output_valid", None),
            "raw_schema_valid": getattr(parser, "last_output_schema_valid", None),
            "repaired": getattr(parser, "last_output_repaired", False),
            "postprocessed": getattr(parser, "last_output_postprocessed", False),
            "grounded_fields": getattr(parser, "last_recovered_fields", []),
            "normalized_schema_valid": True,
            "stage": "experimental" if source == "model" else source,
        }

    def _resources(self) -> Tuple[BuildContext, str]:
        """Datasets and documents the tools can use, for builders and the planner."""
        datasets, self.document_names = self.services.documents.catalog()
        lines = [f"- dataset {name}: columns {', '.join(info['columns'])}" for name, info in datasets.items()]
        lines += [f"- document {name}" for name in self.document_names]
        return BuildContext(datasets=datasets), "\n".join(lines)

    # ── Main loop ───────────────────────────────────────────────────────────
    async def run(
        self,
        goal_prompt: str,
        session_id: Optional[str] = None,
        resume_state: Optional[AgentState] = None,
        conversation: Optional[Dict[str, Any]] = None,
    ) -> AgentState:
        """Full agent loop. Returns the final AgentState after completion or exhaustion.

        ``conversation`` is the previous answer's ``AgentState.conversation``, so that
        "what about south?" can be understood.
        """
        CURRENT_METER.set(self.meter)
        with tracer.start_as_current_span("darkrai.run") as span:
            span.set_attribute("darkrai.goal", goal_prompt[:200])
            state = await self._run(goal_prompt, session_id, resume_state, conversation)
            span.set_attribute("darkrai.session_id", state.session_id)
            return state

    async def _run(
        self,
        goal_prompt: str,
        session_id: Optional[str],
        resume_state: Optional[AgentState],
        conversation: Optional[Dict[str, Any]] = None,
    ) -> AgentState:
        graph = TaskGraphEngine()
        self.build_context, resource_text = await asyncio.to_thread(self._resources)
        self.build_context.goal = goal_prompt
        if resume_state is not None:
            state = resume_state
            state.session_id = session_id or state.session_id
            state.is_paused = self.pause_requested
            state.is_cancelled = self.cancel_requested
            for task in state.tasks.values():
                if task.understanding and task.understanding.get("tool"):
                    self.build_context.readings[task.description] = Understanding.from_details(task.understanding)
                if task.status in (TaskStatus.AWAITING_APPROVAL, TaskStatus.AWAITING_CLARIFICATION):
                    task.status = TaskStatus.READY  # the approval or question is asked again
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
            datasets = self.build_context.datasets
            talk = smalltalk.reply(goal_prompt, datasets, self.document_names)
            if talk is not None:
                return await self._answer_small_talk(goal_prompt, talk, session_id, conversation)

            # ── Phase 1: Parse Goal ──────────────────────────────────────────
            goal_dict = await asyncio.to_thread(self.goal_model.parse_goal, goal_prompt)
            goal = Goal(
                original_prompt=goal_prompt,
                objective=goal_dict.get("objective", goal_prompt),
                entities=goal_dict.get("entities", []),
                constraints=goal_dict.get("constraints", {}),
                required_output=goal_dict.get("required_output", "text summary"),
            )
            await self._emit(
                {"event": "goal_parsed", "goal": goal.model_dump(), "parser_diagnostics": self._parser_diagnostics()}
            )

            # ── Phase 2: Decompose into Tasks (DAG) ──────────────────────────
            follow_up = await asyncio.to_thread(dialogue.resolve, goal_prompt, conversation, datasets)
            with tracer.start_as_current_span("darkrai.plan"):
                if follow_up is not None:
                    self.build_context.readings[follow_up.text] = follow_up.understanding
                    task_list = [Task(description=follow_up.text, understanding=follow_up.understanding.details())]
                else:
                    task_list = await asyncio.to_thread(self.planner_model.decompose, goal, resource_text)
                    task_list = await asyncio.to_thread(self._separate_questions, task_list)
            if follow_up is not None:
                await self._emit({"event": "follow_up", "asked": goal_prompt, "understood": follow_up.text})
            for task in task_list:
                graph.add_task(task)

            state = AgentState(
                session_id=session_id or str(uuid.uuid4()),
                goal=goal,
                tasks=graph.tasks,
                available_tools=self.registry.tool_ids(),
                current_plan=[task.description for task in task_list],
                is_paused=self.pause_requested,
                is_cancelled=self.cancel_requested,
                conversation=conversation,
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
                        "suggested_tool": task.suggested_tool,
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
        max_loop_iterations = 50  # Safety cap — avoids infinite loops
        iterations = 0

        while graph.has_pending_tasks() and iterations < max_loop_iterations:
            if state.is_cancelled:
                await self._emit({"event": "cancelled", "session_id": state.session_id})
                break

            if state.is_paused and not state.is_cancelled:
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

        # ── Phase 4: Answer ──────────────────────────────────────────────────
        final_success = sum(1 for t in graph.tasks.values() if t.status == TaskStatus.SUCCESS)
        total = len(graph.tasks)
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
        task_results = [
            {
                "description": task.description,
                "status": task.status.value,
                "output": task.observation.output if task.observation else None,
                "error": task.observation.error if task.observation else None,
            }
            for task in graph.tasks.values()
        ]
        if not state.is_cancelled:
            items = self._answer_items(graph)
            for result, item in zip(task_results, items, strict=True):
                result["text"] = item["text"]
            state.final_answer = await asyncio.to_thread(
                self.synthesizer.answer, state.goal.original_prompt if state.goal else goal_prompt, task_results
            )
            self._remember(state, graph)
            await self._emit(
                {
                    "event": "answer",
                    "answer": state.final_answer,
                    "source": getattr(self.synthesizer, "last_source", ""),
                    "items": items,
                    "suggestions": await asyncio.to_thread(self._suggestions, state, final_success > 0),
                }
            )
        self._persist_checkpoint(state, "run_completed")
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
                "final_answer": state.final_answer,
                "llm_usage": self.meter.totals(),
            }
        )
        logger.info(f"Agent loop complete: {final_success}/{total} tasks succeeded.")
        return state

    def _separate_questions(self, tasks: List[Task]) -> List[Task]:
        """Split a single task that holds two questions, so that neither is dropped without a word."""
        if len(tasks) != 1 or self.argument_builder.mode == "model":
            return tasks
        text = tasks[0].description
        if self.argument_builder.understand(text, [], self.build_context).exact:
            return tasks
        parts = split_questions(text, self.build_context.datasets)
        return tasks if len(parts) == 1 else [Task(description=part) for part in parts]

    async def _answer_small_talk(
        self, prompt: str, reply: str, session_id: Optional[str], conversation: Optional[Dict[str, Any]]
    ) -> AgentState:
        """Greetings and "what can you do" need no plan and no tools."""
        state = AgentState(
            session_id=session_id or str(uuid.uuid4()),
            goal=Goal(original_prompt=prompt, objective=prompt, required_output="reply"),
            available_tools=self.registry.tool_ids(),
            final_answer=reply,
            conversation=conversation,
        )
        self.current_state = state
        self._persist_checkpoint(state, "small_talk")
        suggestions = await asyncio.to_thread(self._suggestions, state, False)
        item = {"kind": "text", "text": reply, "status": "success"}
        await self._emit(
            {"event": "answer", "answer": reply, "source": "small_talk", "items": [item], "suggestions": suggestions}
        )
        await self._emit(
            {
                "event": "complete",
                "tasks_succeeded": 0,
                "tasks_total": 0,
                "final_outputs": {},
                "final_answer": reply,
                "llm_usage": self.meter.totals(),
            }
        )
        return state

    def _answer_items(self, graph: TaskGraphEngine) -> List[Dict[str, Any]]:
        """One entry per task: the answer in words, its structured parts, and how the question was read."""
        items = []
        has_files = bool(self.build_context.datasets or self.document_names)
        for task in graph.tasks.values():
            understood = task.understanding or {}
            entry: Dict[str, Any] = {
                "task_id": task.task_id,
                "question": task.description,
                "status": task.status.value,
                "tool": task.selected_tool,
                "reading": understood.get("reading", ""),
                "notes": understood.get("notes", []),
            }
            if task.status == TaskStatus.SUCCESS and task.observation is not None:
                entry.update(build_answer(task.observation.output, understood, task.description))
            else:
                error = task.observation.error if task.observation else None
                closest = understood.get("closest")
                # "What colour is Aurora?" was asked of the documents too, so a column list is no explanation.
                about_table = understood.get("concerns_table") or not self.document_names
                reason = understood.get("reason", "") if about_table else ""
                if closest and reason.startswith(NO_SINGLE_FILE):
                    reason = ""  # no table fits and a passage nearly does
                text = explain_failure(error, reason, has_files, bool(closest))
                entry.update(kind="failure", text=text, closest=closest)
            items.append(entry)
        return items

    def _remember(self, state: AgentState, graph: TaskGraphEngine) -> None:
        """Keep what the next question may refer to; a failed question leaves the earlier context in place."""
        answered = [t for t in graph.tasks.values() if t.status == TaskStatus.SUCCESS and t.observation]
        if answered:
            task = answered[-1]
            understanding = Understanding.from_details(task.understanding) if task.understanding else None
            state.conversation = dialogue.remember(
                task.description,
                understanding,
                task.observation.output if task.observation else None,
                state.conversation,
            )

    def _suggestions(self, state: AgentState, answered: bool) -> List[str]:
        asked = state.goal.original_prompt if state.goal else ""
        last = state.conversation if answered else None
        return suggest(self.build_context.datasets, self.services.documents, last, asked)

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

    def _unavailable_tools(self, affordances: Dict[str, bool]) -> List[str]:
        """Tools that cannot succeed here, so the policy never wastes an attempt on them.

        A tool is unavailable when its permissions are not granted, when it has
        nothing to work on (document search with no uploads), or — without an
        LLM argument generator — when no valid input can be built for the task.
        """
        granted = self.executor.granted_permissions
        can_generate = self.argument_builder.llm_generator is not None
        unavailable = []
        for tool_id in self.registry.tool_ids():
            tool = self.registry.get_tool(tool_id)
            if tool is None:
                continue
            if granted is not None and not set(tool.permissions) <= granted:
                unavailable.append(tool_id)
            elif tool_id == "document_search" and not self.services.documents.has_documents():
                unavailable.append(tool_id)
            elif not can_generate and not affordances.get(tool_id, False):
                unavailable.append(tool_id)
        return unavailable

    def _ruled_out(self, understanding: Understanding, unavailable: List[str]) -> List[str]:
        """Answering tools that the reading of the request rules out, whatever the policy prefers."""
        if understanding.exact:
            return [tool for tool in ANSWERING_TOOLS if tool != understanding.tool]
        if understanding.clarification is not None and understanding.asks_about_data:
            return [tool for tool in ANSWERING_TOOLS if tool != "python"]
        ruled_out = ["web_search", "web_fetch"] if understanding.concerns_table else []
        if understanding.clarification is not None and "document_search" not in unavailable:
            # A bare name ("tell me about Aurora"): the documents may simply answer it, so look there before asking.
            ruled_out.append("python")
        return ruled_out

    async def _decline(self, task: Task, graph: TaskGraphEngine, state: AgentState, reason: str) -> None:
        """No tool can answer this, so say so at once instead of trying tools that do not fit."""
        earlier = task.attempt_history[-1].get("error") if task.attempt_history else None
        note = reason or earlier or "No available tool can answer this request."
        if task.observation is None:
            task.observation = Observation(
                status="error", output=None, error=str(note), evidence={"validation": "no_suitable_tool"}
            )
        graph.update_task_status(task.task_id, TaskStatus.FAILED)
        await self._emit(
            {"event": "task_declined", "task_id": task.task_id, "description": task.description, "reason": note}
        )
        await self._emit(
            {
                "event": "task_resolved",
                "task_id": task.task_id,
                "description": task.description,
                "status": task.status.value,
                "attempts": task.attempts,
                "reward": 0.0,
            }
        )
        self._persist_checkpoint(state, f"task_{task.task_id}_declined")

    def _policy_features(self, task: Task, upstream: List[Any]) -> Tuple[Dict[str, bool], Dict[str, float]]:
        """Affordances (can rules build input?) and smoothed empirical reliability per tool."""
        affordances = {
            tool_id: self.argument_builder.deterministic_available(
                tool_id, task.description, upstream, self.build_context
            )
            for tool_id in self.registry.tool_ids()
        }
        profiles = self.reliability.get_profiles()
        reliability = {
            tool_id: (profiles.get(tool_id, {}).get("success_count", 0) + 1)
            / (profiles.get(tool_id, {}).get("total_calls", 0) + 2)
            for tool_id in self.registry.tool_ids()
        }
        return affordances, reliability

    async def _await_approval(
        self, task: Task, tool_id: str, args: Dict[str, Any], state: AgentState
    ) -> Tuple[bool, str]:
        if self.approval_policy == "auto":
            return True, "auto-approved by policy"
        if self.approval_policy == "deny":
            return False, "denied by policy (DARKRAI_APPROVAL_POLICY=deny)"
        task.status = TaskStatus.AWAITING_APPROVAL
        self._persist_checkpoint(state, f"task_{task.task_id}_awaiting_approval")
        await self._emit(
            {
                "event": "approval_required",
                "task_id": task.task_id,
                "description": task.description,
                "tool": tool_id,
                "input_args": args,
            }
        )
        deadline = time.monotonic() + APPROVAL_TIMEOUT_S
        while task.task_id not in self.approval_decisions:
            if state.is_cancelled:
                return False, "run cancelled while waiting for approval"
            if time.monotonic() > deadline:
                return False, "approval timed out"
            await asyncio.sleep(0.2)
        approved, note = self.approval_decisions.pop(task.task_id)
        await self._emit({"event": "approval_resolved", "task_id": task.task_id, "approved": approved, "note": note})
        return approved, note

    async def _await_clarification(
        self, task: Task, tool_id: str, clarification: Any, state: AgentState
    ) -> Optional[str]:
        """Ask the user a clarifying question; returns the chosen option or None."""
        payload = {"task_id": task.task_id, "description": task.description, "tool": tool_id, **clarification.to_dict()}
        if self.clarification_handler is None and self.services.clarification_policy == "decline":
            return None
        task.status = TaskStatus.AWAITING_CLARIFICATION
        self._persist_checkpoint(state, f"task_{task.task_id}_awaiting_clarification")
        await self._emit({"event": "clarification_required", **payload})
        if self.clarification_handler is not None:
            choice = self.clarification_handler(payload)
        else:
            deadline = time.monotonic() + APPROVAL_TIMEOUT_S
            while task.task_id not in self.clarification_answers:
                if state.is_cancelled or time.monotonic() > deadline:
                    break
                await asyncio.sleep(0.2)
            choice = self.clarification_answers.pop(task.task_id, None)
        if choice not in clarification.options:
            choice = None
        task.status = TaskStatus.READY
        await self._emit({"event": "clarification_resolved", "task_id": task.task_id, "choice": choice})
        return choice

    async def _build_with_clarification(
        self, task: Task, tool_id: str, upstream: List[Any], state: AgentState
    ) -> ArgumentProposal:
        """Build tool input; when it needs one answer from the user, ask, rewrite the task, and rebuild."""
        proposal = await asyncio.to_thread(
            self.argument_builder.build, tool_id, task.description, upstream, self.build_context
        )
        for _ in range(MAX_CLARIFICATIONS):
            clarification = proposal.clarification
            if proposal.args is not None or clarification is None:
                break
            choice = await self._await_clarification(task, tool_id, clarification, state)
            rewritten = clarification.apply(task.description, choice) if choice else None
            if rewritten is None:
                proposal.note = f"{proposal.note} Needs clarification: {clarification.question}".strip()
                break
            task.description = rewritten
            proposal = await asyncio.to_thread(
                self.argument_builder.build, tool_id, task.description, upstream, self.build_context
            )
        return proposal

    async def _run_task(self, task: Task, graph: TaskGraphEngine, state: AgentState):
        """Executes a single ready task through the full pipeline."""
        if task.attempts >= task.max_attempts:
            task.status = TaskStatus.FAILED
            graph.update_task_status(task.task_id, TaskStatus.FAILED)
            self._persist_checkpoint(state, f"task_{task.task_id}_retry_budget_exhausted")
            return

        with tracer.start_as_current_span("darkrai.task_attempt") as span:
            span.set_attribute("darkrai.task_id", task.task_id)
            upstream = self._upstream_outputs(task, graph)

            # ── Step 1: Tool selection (contextual policy) ───────────────────
            understanding = await asyncio.to_thread(
                self.argument_builder.understand, task.description, upstream, self.build_context
            )
            task.understanding = {**(task.understanding or {}), **understanding.details()}
            affordances, reliability = await asyncio.to_thread(self._policy_features, task, upstream)
            unavailable = await asyncio.to_thread(self._unavailable_tools, affordances)
            unavailable += self._ruled_out(understanding, unavailable + task.excluded_tools)
            excluded = list(dict.fromkeys(task.excluded_tools + unavailable))
            if not set(self.registry.tool_ids()) - set(excluded):
                await self._decline(task, graph, state, understanding.reason)
                return
            distribution, decision_meta = await asyncio.to_thread(
                self.tool_selector.select_tool_with_metadata,
                task=task,
                registry=self.registry,
                experience_replay=self.experience,
                memory_system=self.memory,
                excluded_tools=excluded,
                state=state,
                affordances=affordances,
                reliability=reliability,
            )
            chosen_tool = decision_meta.get("chosen_tool") or next(iter(distribution))
            task.selected_tool = chosen_tool
            state.memory_context = list(decision_meta.get("retrieved_memories", []))
            span.set_attribute("darkrai.tool", chosen_tool)
            runtime_key = f"{state.session_id}:{task.task_id}:{task.attempts + 1}"
            if decision_meta.get("context") is not None:
                self._pending_policy_updates[runtime_key] = (chosen_tool, decision_meta["context"])

            # ── Step 2: Argument construction (no guessed inputs; ask when one answer would do) ──
            proposal = await self._build_with_clarification(task, chosen_tool, upstream, state)
            input_args = proposal.args
            if proposal.source == "exact_reading":
                # A clarifying answer rewrites the request, so record the reading that was actually used.
                task.understanding = {**task.understanding, **proposal.details}
            elif chosen_tool == "calculator" and input_args and "expression" in input_args:
                task.understanding["reading"] = worked_out(input_args["expression"])
            public_meta = {key: value for key, value in decision_meta.items() if key != "context"}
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
                    "reading": (task.understanding or {}).get("reading", ""),
                    "distribution": distribution,
                    "metadata": public_meta,
                    "runtime_key": runtime_key,
                }
            )

            # ── Step 3: Human approval for side-effecting tools ──────────────
            tool = self.registry.get_tool(chosen_tool)
            if tool is not None and tool.requires_approval and input_args is not None:
                approved, note = await self._await_approval(task, chosen_tool, input_args, state)
                if not approved:
                    await self._reject_task(task, graph, state, chosen_tool, note, runtime_key)
                    return

            # ── Step 4: Execution & normalized observation ───────────────────
            task.status = TaskStatus.RUNNING
            task.attempts += 1
            self._persist_checkpoint(state, f"task_{task.task_id}_running")
            if input_args is None:
                executed_task = self.executor.record_unbuildable_input(task, proposal.note, proposal.source)
            else:
                with tracer.start_as_current_span("darkrai.tool_execute"):
                    executed_task = await asyncio.to_thread(
                        self.executor.execute_task, task, input_args, attempt_already_counted=True
                    )
                executed_task = await self._repair_code(executed_task, chosen_tool, input_args, upstream)

            raw_obs = executed_task.observation
            obs_dict = (
                raw_obs.model_dump()
                if raw_obs is not None
                else {"status": "unknown", "output": None, "error": None, "execution_time": 0.0}
            )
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

    async def _repair_code(self, task: Task, tool_id: str, args: Dict[str, Any], upstream: List[Any]) -> Task:
        """Feed execution errors back to the LLM to fix generated Python (bounded rounds)."""
        generator = self.services.argument_generator
        if generator is None or tool_id != "python":
            return task
        tool_entry = next(t for t in self.registry.list_tools() if t["tool_id"] == tool_id)
        datasets = {name: info.get("columns", []) for name, info in self.build_context.datasets.items()}
        for round_number in range(1, MAX_CODE_REPAIRS + 1):
            observation = task.observation
            if observation is None or observation.status == "success":
                return task
            evidence = observation.evidence or {}
            if evidence.get("failure_injected") or evidence.get("validation") == "permission":
                return task
            from backend.llm.provider import LLMError

            try:
                args = await asyncio.to_thread(
                    generator.repair, tool_entry, task.description, args, observation.error or "", upstream, datasets
                )
            except LLMError as exc:
                logger.info("Code repair unavailable: %s", exc)
                return task
            reason = ungrounded_input(
                tool_id, args, [task.description, self.build_context.goal], _upstream_numbers(upstream)
            )
            if reason:
                logger.info("Repaired code rejected: %s", reason)
                return task
            await self._emit(
                {"event": "code_repaired", "task_id": task.task_id, "round": round_number, "input_args": args}
            )
            task.status = TaskStatus.RUNNING
            task = await asyncio.to_thread(self.executor.execute_task, task, args, attempt_already_counted=True)
            if task.observation is not None:
                task.observation.evidence = {**(task.observation.evidence or {}), "repair_rounds": round_number}
        return task

    async def _reject_task(
        self, task: Task, graph: TaskGraphEngine, state: AgentState, tool_id: str, note: str, runtime_key: str
    ) -> None:
        """A human (or policy) declined the side effect: fail the task without retries or learning."""
        task.attempts += 1
        task.observation = Observation(
            status="error",
            output=None,
            error=f"Not approved: {note}",
            evidence={"approval": "rejected", "attempt": task.attempts, "tool_id": tool_id},
        )
        self._pending_policy_updates.pop(runtime_key, None)
        graph.update_task_status(task.task_id, TaskStatus.FAILED)
        await self._emit(
            {
                "event": "task_resolved",
                "task_id": task.task_id,
                "description": task.description,
                "status": task.status.value,
                "attempts": task.attempts,
                "reward": 0.0,
            }
        )
        self._persist_checkpoint(state, f"task_{task.task_id}_rejected")

    async def _evaluate_and_resolve(
        self,
        task: Task,
        graph: TaskGraphEngine,
        state: AgentState,
        chosen_tool: str,
        obs_dict: Dict[str, Any],
    ) -> None:
        """Finish an attempt from its durable observation, including after restart."""

        # ── Independent evaluation ───────────────────────────────────────────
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
            with tracer.start_as_current_span("darkrai.evaluate"):
                evaluation = await asyncio.to_thread(
                    self.evaluator.evaluate,
                    task,
                    chosen_tool,
                    obs_dict,
                    self.state_encoder.encode_text(state),
                )
        task.evaluation = evaluation
        if not evaluation.get("complete") and chosen_tool == "document_search":
            closest = closest_passage((obs_dict.get("output") or {}).get("matches") or [])
            task.understanding = {**(task.understanding or {}), "closest": closest}
        runtime_key = f"{state.session_id}:{task.task_id}:{task.attempts}"
        await self._emit(
            {
                "event": "task_evaluated",
                "task_id": task.task_id,
                "attempt": task.attempts,
                "runtime_key": runtime_key,
                "evaluation": evaluation,
            }
        )

        # ── Reward, policy update, experience logging & memory ───────────────
        reward = calculate_reward(evaluation, task.attempts, obs_dict.get("execution_time", 0.0))
        task.reward = reward
        pending_update = self._pending_policy_updates.pop(runtime_key, None)

        if injected_failure or uncertain_side_effect:
            # A simulated failure (or an unknown outcome) says nothing about the tool,
            # so it must not train the policy; recording it would bias later decisions.
            await self._emit(
                {
                    "event": "experience_skipped",
                    "task_id": task.task_id,
                    "reason": "failure_injection" if injected_failure else "unknown_outcome",
                    "runtime_key": runtime_key,
                }
            )
        else:
            if pending_update is not None and hasattr(self.tool_selector, "update"):
                tool_id, context = pending_update
                success = 1.0 if evaluation.get("complete") else 0.0
                await asyncio.to_thread(self.tool_selector.update, tool_id, context, success)
                await self._emit(
                    {"event": "policy_updated", "task_id": task.task_id, "tool": tool_id, "reward": success}
                )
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

        # ── Status resolution with retry / replanning ────────────────────────
        if evaluation.get("complete", False):
            graph.update_task_status(task.task_id, TaskStatus.SUCCESS)
            if len(task.attempt_history) > 0:
                await asyncio.to_thread(self.replanner.record_recovery_success, task, self.memory)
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
            replanned = await asyncio.to_thread(self.replanner.replan, task, self.memory)
            replanned.suggested_tool = None if task.suggested_tool == chosen_tool else task.suggested_tool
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
