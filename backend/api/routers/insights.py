"""Read-only views: tools, learning metrics, memory, policy, models, experiments, system."""

from __future__ import annotations

import json
import logging
import platform
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from backend.agent.runtime.services import get_services
from backend.config.paths import PROJECT_ROOT, data_dir
from backend.config.settings import settings
from backend.database.db import DATABASE_URL, DatabaseRepository
from ml.models.registry import ModelRegistry

logger = logging.getLogger(__name__)
router = APIRouter(tags=["insights"])
_model_registry = ModelRegistry()
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"


def _read_report(name: str) -> Dict[str, Any]:
    path = EXPERIMENTS_DIR / "reports" / name
    if not path.exists():
        legacy = EXPERIMENTS_DIR / name
        path = legacy if legacy.exists() else path
    if not path.exists():
        return {"status": "not_run"}
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise ValueError("report must be a JSON object")
        return report
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logger.exception("Could not read report %s", path)
        return {"status": "unavailable", "error": str(exc)}


# ── Tools ────────────────────────────────────────────────────────────────────
@router.get("/tools", tags=["tools"])
def get_tools():
    """Registered tools with schemas, permissions, and approval requirements."""
    return get_services().registry.list_tools()


@router.get("/tools/reliability", tags=["tools"])
def get_tool_reliability():
    """Empirical success rate, latency, and recent errors per tool."""
    return get_services().reliability.get_profiles()


# ── Learning ─────────────────────────────────────────────────────────────────
@router.get("/learning/metrics", tags=["learning"])
def get_learning_metrics():
    return DatabaseRepository.learning_metrics()


@router.get("/learning/history", tags=["learning"])
def get_learning_history(days: int = Query(30, ge=7, le=365)):
    return {"days": DatabaseRepository.learning_history(days)}


@router.get("/learning/persistence", tags=["learning"])
def get_persistence_metrics():
    return DatabaseRepository.persistence_counts()


@router.get("/policy", tags=["learning"])
def get_policy():
    """Contextual-bandit state: updates and learned feature weights per tool."""
    selector = get_services().tool_selector
    policy = getattr(selector, "policy", None)
    return {
        "policy": getattr(selector, "name", type(selector).__name__),
        "exploration": getattr(selector, "exploration", None),
        "arms": policy.stats() if policy is not None else {},
    }


@router.get("/policy/decisions", tags=["learning"])
def get_policy_decisions(limit: int = Query(100, ge=1, le=1000)):
    """Logged decisions with propensities (input for off-policy evaluation)."""
    return {"decisions": DatabaseRepository.list_policy_decisions(limit)}


# ── Memory ───────────────────────────────────────────────────────────────────
@router.get("/memory/strategies", tags=["memory"])
def get_strategies():
    return {"strategies": get_services().memory.strategy.documents}


@router.get("/memory/experiences", tags=["memory"])
def get_memory_experiences(query: Optional[str] = None, top_k: int = Query(10, ge=1, le=50)):
    memory = get_services().memory
    if query:
        return {"query": query, "matches": memory.retrieve_relevant_experiences(query, top_k=top_k)}
    return {
        "episodic": memory.episodic.experiences[-20:],
        "semantic_count": len(memory.semantic.documents),
        "strategy_count": len(memory.strategy.documents),
        "audit_log": memory.memory_audit_log[-10:],
    }


# ── Models & experiments ─────────────────────────────────────────────────────
@router.get("/models/registry", tags=["models"])
def get_model_registry():
    DatabaseRepository.sync_model_registry(_model_registry.get_models())
    return _model_registry.get_models()


@router.get("/experiments/benchmark/latest", tags=["experiments"])
def get_latest_benchmark():
    """Legacy selector benchmark (calculator vs Python on 7 frozen tasks)."""
    report = _read_report("benchmark_report.json")
    if report.get("status") == "unavailable":
        return JSONResponse(status_code=500, content=report)
    return report


@router.get("/experiments/learning-curve/latest", tags=["experiments"])
def get_learning_curve():
    """Policy learning curves (success vs. experience) with confidence intervals and OPE."""
    return _read_report("learning_curve.json")


@router.get("/experiments/e2e/latest", tags=["experiments"])
def get_e2e_report():
    """End-to-end agent evaluation over the task suite."""
    return _read_report("e2e_report.json")


# (prompt set, stage, report file, blind). A run is blind when the code it
# measured had not been changed in response to that prompt set.
# Set 4 (short, everyday questions) measures the whole system; sets 1 and 2 the rules alone.
HANDWRITTEN_RUNS = [
    ("set_4", "before_redesign", "e2e_handwritten_v4_before.json", True),
    ("set_4", "after_redesign", "e2e_handwritten_v4_blind.json", True),
    ("set_4", "current", "e2e_handwritten_v4_hybrid_math.json", False),
    ("set_5", "first_run", "e2e_handwritten_v5_blind.json", True),
    ("set_5", "current", "e2e_handwritten_v5_hybrid_math.json", False),
    ("set_1", "before_fixes", "e2e_handwritten_before_fixes.json", True),
    ("set_1", "current", "e2e_handwritten.json", False),
    ("set_2", "before_fixes", "e2e_handwritten_v2_before_fixes.json", True),
    ("set_2", "after_fixes", "e2e_handwritten_v2_blind.json", True),
    ("set_2", "current", "e2e_handwritten_v2.json", False),
]


@router.get("/experiments/e2e/handwritten", tags=["experiments"])
def get_handwritten_reports():
    """Hand-written prompt sets: success and false-success rates before and after fixes."""
    runs = []
    current_tasks: Dict[str, Any] = {}
    for prompt_set, stage, filename, blind in HANDWRITTEN_RUNS:
        report = _read_report(filename)
        if report.get("status") != "completed":
            continue
        runs.append(
            {
                "set": prompt_set,
                "stage": stage,
                "blind": blind,
                "generated_at": report.get("generated_at"),
                "summary": report.get("cold"),
            }
        )
        if stage == "current":
            current_tasks[prompt_set] = report.get("tasks", {}).get("cold", [])
    return {"status": "completed" if runs else "not_run", "runs": runs, "current_tasks": current_tasks}


# Language-understanding comparison: report files are named by experiments/e2e_harness.py
# (suite stem + "_model" / "_hybrid" / "_llm"). Set 3 was frozen before the model existed.
# (id, label, report stem, file tail, blind). Set 3's blind reports were saved with a
# "_blind" tail before any change made in response to it; "after fixes" is the current code.
LANGUAGE_SUITES = [
    ("set_3_blind", "Set 3", "e2e_handwritten_v3", "_blind", True),
    ("set_3", "Set 3 (after fixes)", "e2e_handwritten_v3", "", False),
    ("set_1", "Set 1", "e2e_handwritten", "", False),
    ("set_2", "Set 2", "e2e_handwritten_v2", "", False),
    ("generated", "Generated", "e2e_report", "", False),
]
LANGUAGE_SYSTEMS = [
    ("rules_before", "Rules (before this work)", "_rules_baseline"),
    ("rules", "Rules + clarification", ""),
    ("model_baseline", "TF-IDF baseline model", "_model_baseline"),
    ("model", "Trained model", "_model"),
    ("hybrid", "Trained model + rules", "_hybrid"),
    ("hybrid_math", "Trained model + rules + maths model", "_hybrid_math"),
    ("llm_unguarded", "Rules + 7B LLM, unchecked", "_llm_unguarded"),
    ("llm", "Rules + 7B LLM + grounding checks", "_llm"),
]


@router.get("/experiments/language", tags=["experiments"])
def get_language_comparison():
    """Rules vs Darkrai's trained language model vs a local LLM, on the same frozen prompt sets."""
    results: Dict[str, Dict[str, Any]] = {}
    for suite, _, stem, tail, _ in LANGUAGE_SUITES:
        for system, _, suffix in LANGUAGE_SYSTEMS:
            if system == "rules_before" and suite != "set_3_blind":
                continue  # the pre-work rules were only measured on set 3
            file_tail = "" if system == "rules_before" else tail
            report = _read_report(f"{stem}{suffix}{file_tail}.json")
            if report.get("status") == "completed":
                results.setdefault(suite, {})[system] = {
                    "summary": report.get("cold"),
                    "generated_at": report.get("generated_at"),
                    "language_model": (report.get("config", {}).get("components") or {}).get("language_model"),
                }
    nlu = _read_report("nlu_report.json")
    offline = None
    if nlu.get("status") == "completed":
        offline = {
            "corpus": nlu.get("corpus"),
            "decontamination": {k: v for k, v in (nlu.get("decontamination") or {}).items() if k != "sample"},
            "models": {
                name: {
                    "train_seconds": data.get("train_seconds"),
                    **{
                        split: {k: v for k, v in (data.get(split) or {}).items() if k != "frame_errors_sample"}
                        for split in ("dev", "test_generated", "dev_handwritten")
                    },
                }
                for name, data in (nlu.get("models") or {}).items()
            },
        }
    return {
        "status": "completed" if results else "not_run",
        "suites": [{"id": s, "label": label, "blind": blind} for s, label, _, _, blind in LANGUAGE_SUITES],
        "systems": [{"id": s, "label": label} for s, label, _ in LANGUAGE_SYSTEMS],
        "results": results,
        "offline": offline,
    }


# ── System ───────────────────────────────────────────────────────────────────
@router.get("/system/status", tags=["system"])
def system_status():
    services = get_services()
    database = "postgresql" if DATABASE_URL.startswith("postgres") else "sqlite"
    return {
        "name": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "python": platform.python_version(),
        "database": database,
        "vector_store": "pgvector" if settings.VECTOR_DATABASE_URL else "local-json",
        "data_dir": str(data_dir()),
        "auth_enabled": bool(settings.DARKRAI_API_KEY),
        "components": services.describe(),
        "counts": {
            **DatabaseRepository.persistence_counts(),
            "documents": len(services.documents.list("document")),
            "datasets": len(services.documents.list("dataset")),
        },
        "reports_available": {
            name: (EXPERIMENTS_DIR / "reports" / name).exists() for name in ("learning_curve.json", "e2e_report.json")
        },
        "workspace_reports": sorted(p.name for p in (Path(data_dir()) / "workspace" / "reports").glob("*.md"))
        if (Path(data_dir()) / "workspace" / "reports").exists()
        else [],
    }
