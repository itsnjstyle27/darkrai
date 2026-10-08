"""Contextual-bandit tool policy (disjoint LinUCB with an informative prior).

Each tool (arm) keeps a Bayesian ridge-regression model of the probability
that choosing it yields a verified success:

    A_a = λI + Σ x xᵀ          b_a = λ μ₀ + Σ r x          θ_a = A_a⁻¹ b_a
    score_a(x) = θ_a·x + α √(xᵀ A_a⁻¹ x)

The context x for an arm concatenates a fixed random projection of the task
embedding (so the policy can learn which *kinds* of task each tool handles)
with arm-specific features: semantic similarity between task and tool
description, whether deterministic input can be built for the tool, whether
the planner suggested it, and its empirical reliability. The prior mean μ₀
weights those arm features, so with no data the policy behaves like the
zero-shot heuristic; every verified outcome then updates the posterior.

Choices are greedy by default (reproducible demos) or Boltzmann-sampled for
exploration. The probability of the chosen action is returned so decisions can
be logged for off-policy evaluation.
"""

from __future__ import annotations

import json
import math
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.config.paths import data_path

EMBEDDING_DIM = 384
PROJECTION_DIM = 24
ARM_FEATURES = ["semantic_similarity", "deterministic_input", "planner_suggested", "reliability", "bias"]
CONTEXT_DIM = PROJECTION_DIM + len(ARM_FEATURES)
# Prior mean over the arm features (projection dims start at 0): the zero-shot heuristic.
PRIOR_WEIGHTS = {"semantic_similarity": 1.5, "deterministic_input": 0.35, "planner_suggested": 0.3, "reliability": 0.1}


class TaskFeaturizer:
    """Sentence embedding → fixed random projection (Johnson–Lindenstrauss), with caching."""

    def __init__(self, encoder: Any, seed: int = 7, cache_size: int = 2048):
        self.encoder = encoder
        rng = np.random.default_rng(seed)
        self.projection = rng.normal(0.0, 1.0 / math.sqrt(PROJECTION_DIM), (EMBEDDING_DIM, PROJECTION_DIM))
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()

    def embed(self, text: str) -> np.ndarray:
        with self._lock:
            if text in self._cache:
                self._cache.move_to_end(text)
                return self._cache[text]
        vector = np.asarray(self.encoder.encode([text])[0], dtype=np.float64)
        vector = vector / (np.linalg.norm(vector) + 1e-9)
        with self._lock:
            self._cache[text] = vector
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return vector

    def task_vector(self, text: str) -> np.ndarray:
        projected = self.embed(text) @ self.projection
        return projected / (np.linalg.norm(projected) + 1e-9)


def arm_context(
    task_vector: np.ndarray, similarity: float, deterministic: bool, suggested: bool, reliability: float
) -> np.ndarray:
    return np.concatenate([task_vector, [similarity, float(deterministic), float(suggested), reliability, 1.0]])


@dataclass
class ArmModel:
    A: np.ndarray
    b: np.ndarray
    updates: int = 0
    successes: float = 0.0

    @classmethod
    def with_prior(cls, strength: float) -> ArmModel:
        prior = np.zeros(CONTEXT_DIM)
        for name, weight in PRIOR_WEIGHTS.items():
            prior[PROJECTION_DIM + ARM_FEATURES.index(name)] = weight
        return cls(A=strength * np.eye(CONTEXT_DIM), b=strength * prior)

    def predict(self, x: np.ndarray, alpha: float) -> Tuple[float, float]:
        A_inv = np.linalg.inv(self.A)
        theta = A_inv @ self.b
        mean = float(theta @ x)
        bonus = float(alpha * math.sqrt(max(0.0, float(x @ A_inv @ x))))
        return mean, bonus

    def update(self, x: np.ndarray, reward: float) -> None:
        self.A += np.outer(x, x)
        self.b += reward * x
        self.updates += 1
        self.successes += reward


class LinUCBPolicy:
    def __init__(
        self,
        alpha: float = 0.3,
        prior_strength: float = 1.0,
        temperature: float = 0.08,
        filepath: Optional[str] = None,
        persist: bool = True,
    ):
        self.alpha = alpha
        self.prior_strength = prior_strength
        self.temperature = temperature
        self.filepath = filepath or data_path("policy", "linucb.json")
        self.persist = persist
        self.arms: Dict[str, ArmModel] = {}
        self._lock = threading.RLock()
        if persist:
            self._load()

    def arm(self, tool_id: str) -> ArmModel:
        with self._lock:
            if tool_id not in self.arms:
                self.arms[tool_id] = ArmModel.with_prior(self.prior_strength)
            return self.arms[tool_id]

    def scores(self, contexts: Dict[str, np.ndarray]) -> Dict[str, Tuple[float, float]]:
        return {tool: self.arm(tool).predict(x, self.alpha) for tool, x in contexts.items()}

    def distribution(self, scores: Dict[str, Tuple[float, float]]) -> Dict[str, float]:
        tools = list(scores)
        values = np.array([mean + bonus for mean, bonus in scores.values()]) / self.temperature
        values -= float(np.max(values))
        weights = np.exp(values)
        probabilities = weights / weights.sum()
        return {tool: float(p) for tool, p in zip(tools, probabilities, strict=True)}

    def update(self, tool_id: str, x: Sequence[float], reward: float) -> None:
        with self._lock:
            self.arm(tool_id).update(np.asarray(x, dtype=np.float64), float(reward))
            if self.persist:
                self._save()

    def stats(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            result = {}
            for tool, model in self.arms.items():
                theta = np.linalg.solve(model.A, model.b)
                arm_weights = theta[PROJECTION_DIM:]
                result[tool] = {
                    "updates": model.updates,
                    "observed_success_rate": round(model.successes / model.updates, 4) if model.updates else None,
                    "feature_weights": {
                        name: round(float(w), 4) for name, w in zip(ARM_FEATURES, arm_weights, strict=True)
                    },
                }
            return result

    def reset(self) -> None:
        with self._lock:
            self.arms = {}
            if self.persist:
                self._save()

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
        payload = {
            "context_dim": CONTEXT_DIM,
            "arms": {
                tool: {
                    "A": model.A.tolist(),
                    "b": model.b.tolist(),
                    "updates": model.updates,
                    "successes": model.successes,
                }
                for tool, model in self.arms.items()
            },
        }
        temporary = self.filepath + ".tmp"
        with open(temporary, "w", encoding="utf-8") as stream:
            json.dump(payload, stream)
        os.replace(temporary, self.filepath)

    def _load(self) -> None:
        if not os.path.exists(self.filepath):
            return
        try:
            with open(self.filepath, encoding="utf-8") as stream:
                payload = json.load(stream)
        except (OSError, json.JSONDecodeError):
            return
        if payload.get("context_dim") != CONTEXT_DIM:
            return  # feature layout changed; start from the prior
        for tool, data in payload.get("arms", {}).items():
            self.arms[tool] = ArmModel(
                A=np.array(data["A"]), b=np.array(data["b"]), updates=data["updates"], successes=data["successes"]
            )


class BanditToolSelector:
    """Tool selection with a contextual bandit; same interface as the heuristic selector."""

    name = "contextual_bandit"

    def __init__(
        self,
        encoder: Any,
        policy: Optional[LinUCBPolicy] = None,
        exploration: Optional[str] = None,
        seed: Optional[int] = None,
    ):
        self.featurizer = TaskFeaturizer(encoder)
        self.policy = policy or LinUCBPolicy()
        self.exploration = (exploration or os.getenv("DARKRAI_POLICY_EXPLORATION") or "greedy").lower()
        self.rng = np.random.default_rng(seed)
        self.last_decision_metadata: Dict[str, Any] = {}
        self._tool_vectors: Dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    def _tool_vector(self, tool: Dict[str, Any]) -> np.ndarray:
        key = tool["tool_id"]
        if key not in self._tool_vectors:
            self._tool_vectors[key] = self.featurizer.embed(
                f"{tool['name']}: {tool.get('usage_hint') or tool['description']}"
            )
        return self._tool_vectors[key]

    def contexts(
        self,
        description: str,
        tools: List[Dict[str, Any]],
        affordances: Optional[Dict[str, bool]] = None,
        suggested_tool: Optional[str] = None,
        reliability: Optional[Dict[str, float]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, float]]]:
        task_embedding = self.featurizer.embed(description)
        task_vector = self.featurizer.task_vector(description)
        contexts, factors = {}, {}
        for tool in tools:
            tool_id = tool["tool_id"]
            similarity = float(task_embedding @ self._tool_vector(tool))
            deterministic = bool((affordances or {}).get(tool_id, False))
            suggested = suggested_tool == tool_id
            rate = float((reliability or {}).get(tool_id, 0.5))
            contexts[tool_id] = arm_context(task_vector, similarity, deterministic, suggested, rate)
            factors[tool_id] = {
                "semantic_similarity": round(similarity, 4),
                "deterministic_input": float(deterministic),
                "planner_suggested": float(suggested),
                "reliability": round(rate, 4),
            }
        return contexts, factors

    def choose(
        self,
        description: str,
        tools: List[Dict[str, Any]],
        excluded: Optional[List[str]] = None,
        affordances: Optional[Dict[str, bool]] = None,
        suggested_tool: Optional[str] = None,
        reliability: Optional[Dict[str, float]] = None,
        explore: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Core decision, independent of runtime objects (used by experiments too)."""
        excluded_set = set(excluded or [])
        candidates = [tool for tool in tools if tool["tool_id"] not in excluded_set] or tools
        contexts, factors = self.contexts(description, candidates, affordances, suggested_tool, reliability)
        scores = self.policy.scores(contexts)
        distribution = self.policy.distribution(scores)
        ranked = dict(sorted(distribution.items(), key=lambda item: item[1], reverse=True))
        sample = self.exploration == "boltzmann" if explore is None else explore
        if sample:
            tools_order = list(distribution)
            chosen = tools_order[int(self.rng.choice(len(tools_order), p=list(distribution.values())))]
            propensity = distribution[chosen]
        else:
            chosen = max(scores, key=lambda tool: sum(scores[tool]))
            propensity = 1.0
        for tool_id, (mean, bonus) in scores.items():
            factors[tool_id].update({"predicted_success": round(mean, 4), "exploration_bonus": round(bonus, 4)})
        return {
            "chosen_tool": chosen,
            "distribution": ranked,
            "propensity": propensity,
            "contexts": {tool: x.tolist() for tool, x in contexts.items()},
            "decision_factors": factors,
            "excluded_tools": sorted(excluded_set),
        }

    def select_tool_with_metadata(
        self,
        task: Any,
        registry: Any,
        experience_replay: Any = None,
        memory_system: Any = None,
        excluded_tools: Optional[List[str]] = None,
        state: Any = None,
        affordances: Optional[Dict[str, bool]] = None,
        reliability: Optional[Dict[str, float]] = None,
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        with self._lock:
            decision = self.choose(
                task.description,
                registry.list_tools(),
                excluded=list(excluded_tools or []) + list(getattr(task, "excluded_tools", []) or []),
                affordances=affordances,
                suggested_tool=getattr(task, "suggested_tool", None),
                reliability=reliability,
            )
        retrieved = []
        rationale = "No similar past experience found."
        if memory_system is not None:
            try:
                retrieved = memory_system.retrieve_relevant_experiences(task.description, top_k=3)
                relevant = [m for m in retrieved if m.get("similarity", 0.0) > 0.45]
                if relevant:
                    rationale = "Similar past experiences: " + "; ".join(
                        f"{m['metadata'].get('tool')} → {m['metadata'].get('outcome')} (similarity {m['similarity']:.2f})"
                        for m in relevant
                    )
            except Exception:  # memory is explanatory only; never block a decision on it
                retrieved = []
        chosen = decision["chosen_tool"]
        metadata = {
            "task_id": getattr(task, "task_id", None),
            "policy": self.name,
            "exploration": self.exploration,
            "chosen_tool": chosen,
            "confidence": round(decision["distribution"][chosen], 4),
            "propensity": round(decision["propensity"], 6),
            "distribution": decision["distribution"],
            "decision_factors": decision["decision_factors"],
            "excluded_tools": decision["excluded_tools"],
            "retrieved_memories": retrieved,
            "memory_rationale": rationale,
            "context": decision["contexts"][chosen],
            "state_context_used": state is not None,
        }
        self.last_decision_metadata = metadata
        return decision["distribution"], metadata

    def update(self, tool_id: str, context: Sequence[float], reward: float) -> None:
        self.policy.update(tool_id, context, reward)
