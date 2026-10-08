"""
StateEncoder: Explicit State Encoder & Persistence (Section 2.2).

Produces:
1. Machine-readable state snapshots that allow every decision to be reconstructed.
2. Structured textual encoding for LLM / Seq2Seq prompts.
3. Dense vector embeddings for similarity matching across historical states.
"""
import os
import json
import logging
import re
from typing import Dict, Any, List, Optional
import numpy as np

from backend.agent.state.models import AgentState, Task, Goal, TaskStatus
from backend.config.paths import data_path

logger = logging.getLogger(__name__)


class StateEncoder:
    """
    Encodes full AgentState into deterministic representations and persists
    snapshots for replay, debugging, and resume operations.
    """

    def __init__(self, snapshot_dir: Optional[str] = None):
        self.snapshot_dir = snapshot_dir or data_path("snapshots")
        os.makedirs(self.snapshot_dir, exist_ok=True)
        self._encoder_model = None

    def _get_encoder(self):
        if self._encoder_model is None:
            from sentence_transformers import SentenceTransformer
            self._encoder_model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        return self._encoder_model

    def encode_text(self, state: AgentState) -> str:
        """
        Creates a rich, deterministic text representation of the state
        consumed by the planner, tool selector, and evaluator.
        """
        # Keep every decision input in one canonical representation. Individual
        # models may truncate this string, while snapshots retain the full state.
        return state.to_vector_text()

    def encode_vector(self, state: AgentState) -> np.ndarray:
        """Encodes the full state into a dense vector embedding."""
        encoder = self._get_encoder()
        text = self.encode_text(state)
        return encoder.encode(text)

    def persist_snapshot(self, state: AgentState, step_name: str = "") -> str:
        """
        Saves a snapshot to disk.
        Returns the absolute filepath of the saved snapshot.
        """
        snap = state.snapshot(step_name=step_name)
        session_dir = os.path.join(self.snapshot_dir, state.session_id)
        os.makedirs(session_dir, exist_ok=True)
        
        existing_indices = [
            int(match.group(1))
            for name in os.listdir(session_dir)
            if (match := re.match(r"snapshot_(\d+)_", name))
        ]
        index = max(existing_indices, default=0) + 1
        filename = f"snapshot_{index:03d}_{step_name or 'step'}.json"
        filepath = os.path.join(session_dir, filename)
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(snap, f, indent=2, default=str)
            
        logger.debug(f"Saved state snapshot to {filepath}")
        return filepath

    @staticmethod
    def reconstruct_from_snapshot(snapshot_data: Dict[str, Any]) -> AgentState:
        """
        Reconstructs an AgentState instance from a stored snapshot dictionary.
        Guarantees that every decision can be reconstructed from a snapshot.
        """
        goal = Goal(**snapshot_data["goal"]) if snapshot_data.get("goal") else None
        tasks = {}
        for tid, t_dict in snapshot_data.get("tasks", {}).items():
            tasks[tid] = Task(**t_dict)
            
        state = AgentState(
            session_id=snapshot_data.get("session_id", ""),
            goal=goal,
            tasks=tasks,
            available_tools=snapshot_data.get("available_tools", []),
            memory_context=snapshot_data.get("memory_context", []),
            previous_actions=snapshot_data.get("previous_actions", []),
            current_plan=snapshot_data.get("current_plan", []),
            resource_constraints=snapshot_data.get("resource_constraints", {}),
            is_paused=snapshot_data.get("is_paused", False),
            is_cancelled=snapshot_data.get("is_cancelled", False),
            pending_evaluation_task_id=snapshot_data.get("pending_evaluation_task_id"),
            snapshots=snapshot_data.get("snapshots", []),
        )
        return state
