"""Long-lived components shared by the API and every AgentRuntime.

Model weights load once per process, and every session reads and writes the
same experience replay, memory, policy, and reliability objects. Separate
copies would each hold a stale view of the JSON stores and overwrite each
other's records on save.

Component selection (all optional, all with deterministic fallbacks):

* ``DARKRAI_LLM_PROVIDER`` — ``anthropic`` | ``ollama`` | ``none`` (default).
  With an LLM, goal parsing, planning, argument/code generation, code repair,
  and answer synthesis use it, and fall back to rules on any failure.
* ``DARKRAI_GOAL_MODEL_PATH`` / ``DARKRAI_PLANNER_MODEL_PATH`` /
  ``DARKRAI_EVALUATOR_MODEL_PATH`` — fine-tuned seq2seq checkpoints; they take
  precedence over the LLM for their stage.
* ``DARKRAI_POLICY`` — ``bandit`` (default contextual bandit) | ``heuristic``.
* ``DARKRAI_TOOL_PERMISSIONS`` — comma-separated grants (default: all).
* ``DARKRAI_APPROVAL_POLICY`` — ``manual`` (default) | ``auto`` | ``deny`` for
  tools that require approval.
* ``DARKRAI_LANGUAGE_MODE`` — ``hybrid`` (default: trained model first, rules
  as fallback) | ``model`` | ``rules``. Without a trained checkpoint
  (``python -m ml.nlu.train``) every mode behaves like ``rules``.
* ``DARKRAI_CLARIFICATION_POLICY`` — ``manual`` (default: ask the user) | ``decline``.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Dict, List, Optional

from backend.documents.store import DocumentStore
from backend.learning.experience import ExperienceReplay
from backend.llm.provider import LLMProvider, get_llm_provider
from backend.memory.memory import MemorySystem, _get_sentence_encoder
from backend.tools.calculator import CalculatorTool
from backend.tools.documents import DocumentSearchTool, ReportWriterTool
from backend.tools.python_executor import PythonExecutorTool
from backend.tools.registry import ToolRegistry
from backend.tools.reliability import ToolReliabilityTracker
from backend.tools.web import WebFetchTool, WebSearchTool

logger = logging.getLogger(__name__)

_UNSET: Any = object()


def build_goal_parser(llm: Optional[LLMProvider]):
    from ml.goal_model.rule_based import RuleBasedGoalParser

    path = os.getenv("DARKRAI_GOAL_MODEL_PATH")
    if path:
        from ml.goal_model.model import GoalUnderstandingModel

        parser = GoalUnderstandingModel(model_name=path, device="cpu")
        parser.source = "model"
        return parser
    if llm is not None:
        from backend.llm.goal_parser import LLMGoalParser

        return LLMGoalParser(llm, fallback=RuleBasedGoalParser())
    return RuleBasedGoalParser()


def build_planner(llm: Optional[LLMProvider], registry: ToolRegistry):
    from ml.planner_model.rule_based import RuleBasedPlanner

    path = os.getenv("DARKRAI_PLANNER_MODEL_PATH")
    if path:
        from ml.planner_model.model import TaskDecompositionModel

        return TaskDecompositionModel(model_name=path, device="cpu")
    if llm is not None:
        from backend.llm.planner import LLMPlanner

        return LLMPlanner(llm, registry.list_tools(), fallback=RuleBasedPlanner())
    return RuleBasedPlanner()


def build_evaluator():
    path = os.getenv("DARKRAI_EVALUATOR_MODEL_PATH")
    if path:
        from ml.evaluator.model import EvaluatorModel

        evaluator = EvaluatorModel(model_name=path, device="cpu")
        evaluator.source = "model"
        return evaluator
    from ml.evaluator.rule_based import RuleBasedEvaluator

    return RuleBasedEvaluator()


def build_registry(documents: Optional[DocumentStore] = None) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(PythonExecutorTool(dataset_loader=documents.dataset_text if documents else None))
    if documents is not None:
        registry.register(DocumentSearchTool(documents))
    registry.register(WebSearchTool())
    registry.register(WebFetchTool())
    registry.register(ReportWriterTool())
    return registry


def build_selector(policy: Any = None):
    choice = (os.getenv("DARKRAI_POLICY") or "bandit").lower()
    if choice == "heuristic":
        from ml.tool_selector.model import ToolSelectionModel

        return ToolSelectionModel(device="cpu")
    from ml.policy.bandit import BanditToolSelector

    return BanditToolSelector(_get_sentence_encoder("all-MiniLM-L6-v2"), policy=policy)


def granted_permissions() -> Optional[List[str]]:
    raw = os.getenv("DARKRAI_TOOL_PERMISSIONS")
    if raw is None or raw.strip().lower() in ("", "all"):
        return None
    return [item.strip() for item in raw.split(",") if item.strip()]


class AgentServices:
    def __init__(
        self,
        experience: Optional[ExperienceReplay] = None,
        memory: Optional[MemorySystem] = None,
        reliability: Optional[ToolReliabilityTracker] = None,
        documents: Optional[DocumentStore] = None,
        policy: Any = None,
        llm: Any = _UNSET,
        approval_policy: Optional[str] = None,
        nlu: Any = _UNSET,
        language_mode: Optional[str] = None,
        clarification_policy: Optional[str] = None,
        math_model: Any = _UNSET,
    ):
        from backend.agent.executor.argument_builder import LANGUAGE_MODES, ToolArgumentBuilder
        from backend.llm.arguments import LLMArgumentGenerator
        from backend.llm.synthesizer import AnswerSynthesizer

        logger.info("Initialising Darkrai services (loads model weights once)...")
        self.llm: Optional[LLMProvider] = get_llm_provider() if llm is _UNSET else llm
        self.documents = documents or DocumentStore()
        self.registry = build_registry(self.documents)
        self.reliability = reliability or ToolReliabilityTracker()
        self.experience = experience or ExperienceReplay()
        self.memory = memory or MemorySystem()
        self.tool_selector = build_selector(policy)
        self.goal_model = build_goal_parser(self.llm)
        self.planner_model = build_planner(self.llm, self.registry)
        self.evaluator = build_evaluator()
        self.argument_generator = LLMArgumentGenerator(self.llm) if self.llm else None
        mode = (language_mode or os.getenv("DARKRAI_LANGUAGE_MODE") or "hybrid").lower()
        if mode not in LANGUAGE_MODES:
            raise ValueError(f"DARKRAI_LANGUAGE_MODE must be one of {LANGUAGE_MODES}")
        if nlu is _UNSET:
            from ml.nlu.predictor import load_predictor

            nlu = load_predictor() if mode != "rules" else None
        if nlu is None and mode != "rules":
            logger.info("No trained language model found; language mode falls back to rules.")
        self.nlu = nlu
        if math_model is _UNSET:
            from ml.mathwp.predictor import load_math_predictor

            math_model = load_math_predictor() if mode != "rules" else None
        self.math_model = math_model
        self.argument_builder = ToolArgumentBuilder(
            llm_generator=self.argument_generator, registry=self.registry, nlu=nlu, mode=mode, math=math_model
        )
        self.language_mode = self.argument_builder.mode
        self.synthesizer = AnswerSynthesizer(self.llm)
        self.granted_permissions = granted_permissions()
        self.approval_policy = (approval_policy or os.getenv("DARKRAI_APPROVAL_POLICY") or "manual").lower()
        # How a clarifying question is answered: "manual" (the user, via UI/API) or "decline" (never ask).
        self.clarification_policy = (
            clarification_policy or os.getenv("DARKRAI_CLARIFICATION_POLICY") or "manual"
        ).lower()

    def describe(self) -> Dict[str, Any]:
        """Configuration summary for the system-status endpoint."""
        return {
            "llm": {"provider": self.llm.name, "model": self.llm.model} if self.llm else None,
            "goal_parser": getattr(self.goal_model, "source", "model"),
            "planner": getattr(self.planner_model, "source", "model"),
            "evaluator": getattr(self.evaluator, "source", "model"),
            "policy": getattr(self.tool_selector, "name", type(self.tool_selector).__name__),
            "policy_exploration": getattr(self.tool_selector, "exploration", None),
            "granted_permissions": self.granted_permissions or "all",
            "approval_policy": self.approval_policy,
            "language_mode": self.language_mode,
            "language_model": getattr(self.nlu, "name", None),
            "math_model": getattr(self.argument_builder.math, "name", None),
            "clarification_policy": self.clarification_policy,
            "tools": self.registry.tool_ids(),
        }


_shared: Optional[AgentServices] = None
_shared_lock = threading.Lock()


def get_services() -> AgentServices:
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = AgentServices()
        return _shared
