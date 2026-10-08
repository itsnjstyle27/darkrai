import json
import logging
import os
import threading
from typing import Dict, Any, Optional

from backend.config.paths import data_path

logger = logging.getLogger(__name__)

class ExperienceReplay:
    """
    Stores historical execution tuples and calculates success rates.
    Used for Contextual Bandits tool ranking over time.
    """
    def __init__(self, filepath: Optional[str] = None):
        self.filepath = filepath or data_path("experiences.json")
        self.experiences = []
        self._lock = threading.RLock()
        self._load()
        
    def _load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r") as f:
                    self.experiences = json.load(f)
            except Exception as e:
                logger.error(f"Failed to load experiences: {e}")
                
    def _save(self):
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
        with open(self.filepath, "w") as f:
            json.dump(self.experiences, f, indent=2)
            
    def record(self, state: Dict[str, Any], action: str, observation: Dict[str, Any], reward: float):
        with self._lock:
            self.experiences.append({
                "state": state,
                "action": action,
                "observation": observation,
                "reward": reward
            })
            self._save()
        
    def get_tool_success_rates(self) -> Dict[str, float]:
        """Provides historical reward averages per tool"""
        stats = {}
        with self._lock:
            experiences = list(self.experiences)
        for exp in experiences:
            tool = exp["action"]
            if tool not in stats:
                stats[tool] = []
            stats[tool].append(exp["reward"])
            
        return {k: sum(v)/len(v) for k, v in stats.items()}
