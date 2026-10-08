"""Long-lived components shared by the API and every AgentRuntime.

Model weights load once per process, and every session reads and writes the
same experience replay, memory, and reliability objects. Separate copies would
each hold a stale view of the JSON stores and overwrite each other's records
on save.

Fine-tuned checkpoints are used when their path variables are set; otherwise
the deterministic rule-based components run. Base (un-tuned) flan-t5 never
produces valid JSON for these prompts, so loading it by default only adds
latency while every call falls back anyway.
"""

import logging
import os
import threading
from typing import Optional

from backend.learning.experience import ExperienceReplay
from backend.memory.memory import MemorySystem
from backend.tools.calculator import CalculatorTool
from backend.tools.python_executor import PythonExecutorTool
from backend.tools.registry import ToolRegistry
from backend.tools.reliability import ToolReliabilityTracker

logger = logging.getLogger(__name__)


def build_goal_parser():
    path = os.getenv("DARKRAI_GOAL_MODEL_PATH")
    if path:
        from ml.goal_model.model import GoalUnderstandingModel

        parser = GoalUnderstandingModel(model_name=path, device="cpu")
        parser.source = "model"
        return parser
    from ml.goal_model.rule_based import RuleBasedGoalParser

    return RuleBasedGoalParser()


def build_planner():
    path = os.getenv("DARKRAI_PLANNER_MODEL_PATH")
    if path:
        from ml.planner_model.model import TaskDecompositionModel

        return TaskDecompositionModel(model_name=path, device="cpu")
    from ml.planner_model.rule_based import RuleBasedPlanner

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


def build_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(PythonExecutorTool())
    return registry


class AgentServices:
    def __init__(
        self,
        experience: Optional[ExperienceReplay] = None,
        memory: Optional[MemorySystem] = None,
        reliability: Optional[ToolReliabilityTracker] = None,
    ):
        from ml.tool_selector.model import ToolSelectionModel

        logger.info("Initialising Darkrai services (loads model weights once)...")
        self.registry = build_registry()
        self.reliability = reliability or ToolReliabilityTracker()
        self.experience = experience or ExperienceReplay()
        self.memory = memory or MemorySystem()
        self.tool_selector = ToolSelectionModel(device="cpu")
        self.goal_model = build_goal_parser()
        self.planner_model = build_planner()
        self.evaluator = build_evaluator()


_shared: Optional[AgentServices] = None
_shared_lock = threading.Lock()


def get_services() -> AgentServices:
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = AgentServices()
        return _shared
