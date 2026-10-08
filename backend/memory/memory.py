import json
import logging
import os
import threading
import uuid
from typing import Any, Dict, List, Optional, Protocol

import numpy as np
from sentence_transformers import SentenceTransformer

from backend.config.paths import data_path

logger = logging.getLogger(__name__)
_ENCODER_CACHE: Dict[tuple, SentenceTransformer] = {}
_ENCODER_CACHE_LOCK = threading.Lock()


def _get_sentence_encoder(model_name: str, device: str = "cpu") -> SentenceTransformer:
    key = (model_name, device)
    with _ENCODER_CACHE_LOCK:
        if key not in _ENCODER_CACHE:
            _ENCODER_CACHE[key] = SentenceTransformer(model_name, device=device)
        return _ENCODER_CACHE[key]


class VectorBackend(Protocol):
    """Interface shared by the JSON-file and pgvector stores."""

    @property
    def documents(self) -> List[Dict[str, Any]]: ...

    def add(self, text: str, metadata: Dict[str, Any], runtime_key: Optional[str] = None) -> None: ...

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]: ...

    def delete_where(self, key: str, value: Any) -> int: ...


class EpisodicMemory:
    def __init__(self, filepath: Optional[str] = None):
        self.filepath = filepath or data_path("memory", "episodic.json")
        self.experiences: List[Dict[str, Any]] = []
        self._lock = threading.RLock()
        self._load()

    def _load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, encoding="utf-8") as f:
                    self.experiences = json.load(f)
            except Exception as e:
                logger.warning(f"Could not load episodic memory: {e}")

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump(self.experiences, f, indent=2, default=str)
        except Exception as e:
            logger.warning(f"Could not save episodic memory: {e}")

    def add(self, goal: Any, task_sequence: List[Any], tools_used: List[str], outcome: str, reward: float):
        entry = {
            "id": str(uuid.uuid4()),
            "goal": str(goal),
            "tasks": [str(t) for t in task_sequence],
            "tools": tools_used,
            "outcome": outcome,
            "reward": float(reward),
        }
        with self._lock:
            self.experiences.append(entry)
            self._save()
        return entry


class VectorStore:
    """Local vector store for Semantic and Strategy memory with disk persistence."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", filepath: Optional[str] = None):
        self.filepath = filepath
        self.encoder = _get_sentence_encoder(model_name, device="cpu")
        self.documents: List[Dict[str, Any]] = []
        self.embeddings: List[np.ndarray] = []
        self._lock = threading.RLock()
        if self.filepath:
            self._load()

    def _load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, encoding="utf-8") as f:
                    data = json.load(f)
                    self.documents = data.get("documents", [])
                    if self.documents:
                        texts = [d["text"] for d in self.documents]
                        self.embeddings = list(self.encoder.encode(texts))
            except Exception as e:
                logger.warning(f"Failed to load vector store from {self.filepath}: {e}")

    def _save(self):
        if not self.filepath:
            return
        try:
            os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump({"documents": self.documents}, f, indent=2, default=str)
        except Exception as e:
            logger.warning(f"Failed to save vector store to {self.filepath}: {e}")

    def add(self, text: str, metadata: Dict[str, Any], runtime_key: Optional[str] = None):
        emb = self.encoder.encode([text])[0]
        with self._lock:
            if runtime_key and any(doc.get("metadata", {}).get("runtime_key") == runtime_key for doc in self.documents):
                return
            if runtime_key:
                metadata = {**metadata, "runtime_key": runtime_key}
            self.documents.append({"text": text, "metadata": metadata})
            self.embeddings.append(emb)
            self._save()

    def delete_where(self, key: str, value: Any) -> int:
        """Remove documents whose metadata[key] == value; returns the count removed."""
        with self._lock:
            keep = [index for index, doc in enumerate(self.documents) if doc.get("metadata", {}).get(key) != value]
            removed = len(self.documents) - len(keep)
            if removed:
                self.documents = [self.documents[index] for index in keep]
                self.embeddings = [self.embeddings[index] for index in keep]
                self._save()
            return removed

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        with self._lock:
            documents = list(self.documents)
            embeddings = list(self.embeddings)
        if not embeddings:
            return []

        q_emb = self.encoder.encode([query])[0]
        embs = np.array(embeddings)

        norm_embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)
        norm_q = q_emb / (np.linalg.norm(q_emb) + 1e-9)
        sims = np.dot(norm_embs, norm_q)

        indices = np.argsort(sims)[::-1][:top_k]
        results = []
        for i in indices:
            doc = dict(documents[i])
            doc["similarity"] = float(sims[i])
            results.append(doc)
        return results


class MemorySystem:
    """
    Unified episodic, semantic, and strategy memory (Section 2.6).
    Enables retrieval of past experiences by embedding similarity to influence policy decisions.
    """

    MAX_AUDIT_ENTRIES = 200

    def __init__(self, base_dir: Optional[str] = None):
        self.base_dir = base_dir or data_path("memory")
        os.makedirs(self.base_dir, exist_ok=True)
        self.episodic = EpisodicMemory(os.path.join(self.base_dir, "episodic.json"))
        from backend.config.settings import settings

        vector_url = os.getenv("VECTOR_DATABASE_URL") or settings.VECTOR_DATABASE_URL
        self.semantic: VectorBackend
        self.strategy: VectorBackend
        if vector_url:
            # Import lazily so local SQLite/file-backed development does not
            # require pgvector or a running PostgreSQL server.
            from backend.memory.pgvector_store import PostgresVectorStore

            self.semantic = PostgresVectorStore("semantic", vector_url)
            self.strategy = PostgresVectorStore("strategy", vector_url)
        else:
            self.semantic = VectorStore(filepath=os.path.join(self.base_dir, "semantic.json"))
            self.strategy = VectorStore(filepath=os.path.join(self.base_dir, "strategy.json"))
        self.memory_audit_log: List[Dict[str, Any]] = []

    def store_strategy(
        self,
        task_type: str,
        strategy: List[str],
        success_rate: float,
        runtime_key: Optional[str] = None,
    ):
        text = f"Strategy for {task_type}: {', '.join(strategy)}"
        self.strategy.add(
            text,
            {"task_type": task_type, "strategy": strategy, "success_rate": success_rate},
            runtime_key=runtime_key,
        )

    def store_experience(
        self,
        task_desc: str,
        tool_used: str,
        reward: float,
        observation: Dict[str, Any],
        runtime_key: Optional[str] = None,
    ):
        """Embeds and indexes a state-action-observation-reward experience tuple."""
        outcome = "success" if reward > 0.5 else "failure"
        text = f"Task: {task_desc} | Tool: {tool_used} | Outcome: {outcome} | Reward: {reward:.2f}"
        metadata = {
            "task_desc": task_desc,
            "tool": tool_used,
            "reward": reward,
            "outcome": outcome,
            "observation_status": observation.get("status", "unknown") if observation else "unknown",
        }
        self.semantic.add(text, metadata, runtime_key=runtime_key)

    def retrieve_relevant_experiences(self, task_desc: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Retrieves top-k similar historical task experiences."""
        return self.semantic.search(task_desc, top_k=top_k)

    def record_why_used(self, task_id: str, retrieved_memories: List[Dict[str, Any]], chosen_tool: str, rationale: str):
        """Section 2.6: Record why a memory was used to influence the decision."""
        log_entry = {
            "task_id": task_id,
            "chosen_tool": chosen_tool,
            "rationale": rationale,
            "memories_consulted": [
                {
                    "text": m.get("text"),
                    "similarity": m.get("similarity", 0.0),
                    "tool": m.get("metadata", {}).get("tool"),
                    "reward": m.get("metadata", {}).get("reward"),
                }
                for m in retrieved_memories
            ],
        }
        self.memory_audit_log.append(log_entry)
        del self.memory_audit_log[: -self.MAX_AUDIT_ENTRIES]
