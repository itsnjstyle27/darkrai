"""
ModelRegistry: Lightweight model registry tracking model versions, checkpoints, hyperparameters, and evaluation metrics (Section 3.5).
"""
import os
import json
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


DEFAULT_REGISTRY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "registry.json")


class ModelRegistry:
    def __init__(self, filepath: str = DEFAULT_REGISTRY_PATH):
        self.filepath = filepath
        self.registry: Dict[str, List[Dict[str, Any]]] = {}
        self._load()

    def _load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    self.registry = json.load(f)
            except Exception as e:
                logger.warning(f"Could not load model registry: {e}")
                self.registry = {}
        else:
            # Keep the registry empty until real training/evaluation creates an entry.
            self.registry = {"goal_model": [], "tool_selector": [], "evaluator": []}
            self._save()

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump(self.registry, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not save model registry: {e}")

    def register_model(
        self,
        model_name: str,
        version: str,
        stage: str,
        dataset_version: str,
        hyperparameters: Dict[str, Any],
        metrics: Dict[str, Any],
        checkpoint_path: str = "",
    ):
        if stage not in self.registry:
            self.registry[stage] = []

        entry = {
            "model_name": model_name,
            "version": version,
            "stage": stage,
            "training_date": datetime.utcnow().isoformat(),
            "dataset_version": dataset_version,
            "hyperparameters": hyperparameters,
            "metrics": metrics,
            "checkpoint_path": checkpoint_path,
        }
        existing_index = next(
            (
                index
                for index, registered in enumerate(self.registry[stage])
                if registered.get("model_name") == model_name and registered.get("version") == version
            ),
            None,
        )
        if existing_index is None:
            self.registry[stage].append(entry)
        else:
            self.registry[stage][existing_index] = entry
        self._save()
        logger.info(f"Registered model {model_name} ({version}) for stage '{stage}'")
        return entry

    def get_models(self) -> Dict[str, List[Dict[str, Any]]]:
        return self.registry

    def get_latest_version(self, stage: str) -> Optional[Dict[str, Any]]:
        models = self.registry.get(stage, [])
        return models[-1] if models else None
