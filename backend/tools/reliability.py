"""
ToolReliabilityTracker: Maintains empirical performance and reliability profiles for tools (Section 3.7).
Tracks success rates, average latency, recent errors, and execution counts.
"""
import os
import json
import logging
import threading
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

from backend.config.paths import data_path

logger = logging.getLogger(__name__)


class ToolReliabilityTracker:
    def __init__(self, filepath: Optional[str] = None):
        self.filepath = filepath or data_path("tool_reliability.json")
        self.profiles: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._load()

    def _load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    self.profiles = json.load(f)
            except Exception as e:
                logger.warning(f"Could not load tool reliability profiles: {e}")
                self.profiles = {}

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump(self.profiles, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not save tool reliability profiles: {e}")

    def record_execution(
        self,
        tool_id: str,
        success: bool,
        latency_ms: float,
        error: str = None,
        task_type: str = "general",
    ):
        with self._lock:
            self._record(tool_id, success, latency_ms, error, task_type)

    def _record(self, tool_id: str, success: bool, latency_ms: float, error: Optional[str], task_type: str):
        if tool_id not in self.profiles:
            self.profiles[tool_id] = {
                "tool_id": tool_id,
                "total_calls": 0,
                "success_count": 0,
                "failure_count": 0,
                "success_rate": 1.0,
                "avg_latency_ms": 0.0,
                "recent_errors": [],
                "task_performance": {},
                "last_updated": datetime.now(timezone.utc).isoformat(),
            }

        prof = self.profiles[tool_id]
        prof["total_calls"] += 1
        if success:
            prof["success_count"] += 1
        else:
            prof["failure_count"] += 1
            if error:
                prof["recent_errors"].append({
                    "error": error[:200],
                    "timestamp": datetime.now(timezone.utc).isoformat()
                })
                # Keep only last 5 errors
                prof["recent_errors"] = prof["recent_errors"][-5:]

        # Update success rate
        prof["success_rate"] = round(prof["success_count"] / prof["total_calls"], 3)

        # Update moving average latency
        prev_avg = prof["avg_latency_ms"]
        n = prof["total_calls"]
        prof["avg_latency_ms"] = round(((prev_avg * (n - 1)) + latency_ms) / n, 2)

        # Task type performance
        if task_type not in prof["task_performance"]:
            prof["task_performance"][task_type] = {"calls": 0, "successes": 0}
        prof["task_performance"][task_type]["calls"] += 1
        if success:
            prof["task_performance"][task_type]["successes"] += 1

        prof["last_updated"] = datetime.now(timezone.utc).isoformat()
        self._save()

    def get_profiles(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return json.loads(json.dumps(self.profiles))

    def get_tool_profile(self, tool_id: str) -> Dict[str, Any]:
        return self.profiles.get(tool_id, {
            "tool_id": tool_id,
            "total_calls": 0,
            "success_rate": 1.0,
            "avg_latency_ms": 0.0,
            "recent_errors": []
        })
