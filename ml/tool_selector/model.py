import logging
import threading
from typing import Any, Dict, List, Optional, Tuple

import torch

from backend.agent.state.models import AgentState, Task
from backend.memory.memory import _get_sentence_encoder
from backend.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class ToolSelectionModel:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading ToolSelectionModel ({model_name}) on {self.device}...")
        # Shared with memory: one copy of the encoder weights per process.
        self.model = _get_sentence_encoder(model_name, device=self.device)
        self.last_decision_metadata: Dict[str, Any] = {}
        self._decision_lock = threading.Lock()

    name = "heuristic"

    def select_tool_with_metadata(self, **kwargs) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """Thread-safe selection for concurrent sessions sharing one selector."""
        kwargs.pop("affordances", None)  # features used only by the bandit policy
        kwargs.pop("reliability", None)
        with self._decision_lock:
            distribution = self.select_tool(**kwargs)
            return distribution, dict(self.last_decision_metadata)

    def select_tool(
        self,
        task: Task,
        registry: ToolRegistry,
        experience_replay=None,
        memory_system=None,
        excluded_tools: Optional[List[str]] = None,
        state: Optional[AgentState] = None,
    ) -> Dict[str, float]:
        available_tools = registry.list_tools()
        if not available_tools:
            return {}

        tool_ids = [t["tool_id"] for t in available_tools]
        tool_descriptions = [f"{t['name']}: {t['description']}" for t in available_tools]

        task_emb = self.model.encode(task.description, convert_to_tensor=True, device=self.device)
        if state is not None:
            state_emb = self.model.encode(state.to_vector_text()[:1600], convert_to_tensor=True, device=self.device)
            task_emb = torch.nn.functional.normalize(task_emb * 0.85 + state_emb * 0.15, dim=0)
        tool_embs = self.model.encode(tool_descriptions, convert_to_tensor=True, device=self.device)

        from sentence_transformers.util import cos_sim

        similarities = cos_sim(task_emb, tool_embs)[0]

        # 1. Historical Bandit Boost (Experience Replay)
        historical_boosts = torch.zeros_like(similarities)
        if experience_replay:
            success_rates = experience_replay.get_tool_success_rates()
            for idx, tid in enumerate(tool_ids):
                if tid in success_rates:
                    historical_boosts[idx] = success_rates[tid] * 0.4

        # 2. Semantic Memory Boost & Retrieval (Section 2.6)
        memory_boosts = torch.zeros_like(similarities)
        retrieved_memories = []
        memory_rationale = "No previous memory consulted."
        memory_reasons = []

        if memory_system and hasattr(memory_system, "retrieve_relevant_experiences"):
            try:
                # Let the nearest prior outcome guide this decision. Pooling several
                # broad matches can let unrelated tools cancel useful local evidence.
                # Memories are keyed by task text, so query with the task alone: adding
                # the shared goal/state text makes sibling tasks in one goal look alike
                # and lets one task's failure steer another task's tool choice.
                memory_query = task.description
                retrieved_memories = memory_system.retrieve_relevant_experiences(memory_query, top_k=1)
                for mem in retrieved_memories:
                    sim = mem.get("similarity", 0.0)
                    meta = mem.get("metadata", {})
                    mem_tool = meta.get("tool")
                    mem_reward = meta.get("reward", 0.0)

                    if sim > 0.25 and mem_tool in tool_ids:
                        t_idx = tool_ids.index(mem_tool)
                        # Reward > 0.5 boosts the associated tool; failures penalize it.
                        # The cap below prevents several near-duplicate memories from
                        # overwhelming a strong semantic match.
                        shift = (mem_reward - 0.5) * 0.6 * sim
                        memory_boosts[t_idx] += shift
                        memory_reasons.append(
                            f"Retrieved memory with similarity {sim:.2f} for tool '{mem_tool}' "
                            f"(historical reward: {mem_reward:.2f}); evidence weight: {shift:+.2f}."
                        )
                if memory_reasons:
                    memory_boosts = torch.clamp(memory_boosts, min=-0.15, max=0.15)
                    memory_rationale = " ".join(memory_reasons) + " Per-tool memory shift is capped at +/-0.15."
            except Exception as e:
                logger.warning(f"Memory retrieval boost failed: {e}")

        combined_logits = similarities + historical_boosts + memory_boosts

        # 3. Strategy Diversity / Excluded Tools Masking (Section 2.4)
        active_excluded = set(excluded_tools or [])
        if hasattr(task, "excluded_tools") and task.excluded_tools:
            active_excluded.update(task.excluded_tools)

        for idx, tid in enumerate(tool_ids):
            if tid in active_excluded and len(active_excluded) < len(tool_ids):
                combined_logits[idx] = -1e9  # Zero out probability of failed tool

        temperature = 0.2
        scaled = combined_logits / temperature
        probabilities = torch.nn.functional.softmax(scaled, dim=0).cpu().numpy()

        distribution = {tool_id: float(prob) for tool_id, prob in zip(tool_ids, probabilities, strict=True)}
        sorted_dist = dict(sorted(distribution.items(), key=lambda item: item[1], reverse=True))

        top_tool = next(iter(sorted_dist))
        top_prob = sorted_dist[top_tool]

        if memory_system and hasattr(memory_system, "record_why_used"):
            memory_system.record_why_used(
                task_id=task.task_id,
                retrieved_memories=retrieved_memories,
                chosen_tool=top_tool,
                rationale=memory_rationale,
            )

        # Save metadata for Section 3.4 Decision Metadata Panel
        self.last_decision_metadata = {
            "task_id": task.task_id,
            "chosen_tool": top_tool,
            "confidence": round(float(top_prob), 4),
            "distribution": sorted_dist,
            "retrieved_memories": retrieved_memories,
            "memory_rationale": memory_rationale,
            "excluded_tools": list(active_excluded),
            "state_context_used": state is not None,
            "decision_factors": {
                tool_id: {
                    "semantic_similarity": round(float(similarities[idx].item()), 4),
                    "historical_reward_boost": round(float(historical_boosts[idx].item()), 4),
                    "memory_boost": round(float(memory_boosts[idx].item()), 4),
                }
                for idx, tool_id in enumerate(tool_ids)
            },
        }

        return sorted_dist
