"""Evidence-based evaluator used when no fine-tuned evaluator is configured.

It judges an attempt only from the normalized observation, never from the
actor's own claim of success, and reports which checks drove the verdict.
"""

import math
import re
from typing import Any, Dict

from backend.agent.executor.argument_builder import requests_report

RELEVANCE_THRESHOLD = 0.35
_STOPWORDS = {
    "what",
    "which",
    "when",
    "where",
    "does",
    "have",
    "with",
    "from",
    "that",
    "this",
    "there",
    "their",
    "about",
    "many",
    "much",
    "long",
    "show",
    "find",
    "tell",
    "give",
    "into",
    "each",
    "your",
    "will",
}


def _terms(text: str) -> set:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {word.rstrip("s") for word in words if len(word) >= 4 and word not in _STOPWORDS}


def _shares_terms(query: str, matches: list) -> bool:
    """At least one content word of the question appears in a retrieved passage."""
    wanted = _terms(query)
    if not wanted:
        return True
    return any(wanted & _terms(str(match.get("text", ""))) for match in matches)


class RuleBasedEvaluator:
    source = "rule_based"

    def evaluate(self, task: Any, action: str, observation: Dict[str, Any], state_context: str = "") -> Dict[str, Any]:
        evidence = observation.get("evidence") or {}
        checks: Dict[str, bool] = {"tool_reported_success": observation.get("status") == "success"}
        if not checks["tool_reported_success"]:
            return {
                "success_probability": 0.05,
                "quality_score": 0.0,
                "complete": False,
                "failure_reason": observation.get("error") or "Tool reported a failure without an error message.",
                "evaluator": self.source,
                "checks": checks,
            }

        output = observation.get("output")
        quality = 1.0
        checks["output_schema_valid"] = evidence.get("output_schema_valid", True) is not False
        if action == "calculator":
            result = output.get("result") if isinstance(output, dict) else None
            checks["finite_numeric_result"] = isinstance(result, (int, float)) and math.isfinite(result)
        elif action == "python":
            stdout = output.get("stdout", "") if isinstance(output, dict) else ""
            stderr = output.get("stderr", "") if isinstance(output, dict) else ""
            checks["non_empty_stdout"] = bool(stdout.strip())
            checks["stdout_not_truncated"] = "[output truncated]" not in stdout
            if stderr.strip():
                quality -= 0.2
            if not checks["stdout_not_truncated"]:
                quality -= 0.3
        elif action == "web_search":
            results = output.get("results", []) if isinstance(output, dict) else []
            checks["has_results"] = bool(results)
            checks["results_have_text"] = any(str(item.get("snippet", "")).strip() for item in results)
        elif action == "document_search":
            matches = output.get("matches", []) if isinstance(output, dict) else []
            checks["has_passages"] = bool(matches)
            best = max((float(item.get("score", 0.0)) for item in matches), default=0.0)
            # Retrieval always returns *something*; an unrelated passage must not count as an
            # answer. On the bundled corpus, answering passages score >= 0.378 and unrelated
            # questions <= 0.332, so 0.35 separates them; lexical overlap guards the threshold.
            checks["relevant_passage"] = best >= RELEVANCE_THRESHOLD
            checks["shares_query_terms"] = _shares_terms(getattr(task, "description", "") or "", matches)
            if best < 0.45:
                quality -= 0.3
        elif action == "web_fetch":
            text = output.get("text", "") if isinstance(output, dict) else ""
            checks["readable_text"] = len(text.strip()) >= 40
            flags = output.get("injection_flags", []) if isinstance(output, dict) else []
            checks["no_injection_phrasing"] = not flags
            if flags:
                quality -= 0.4
        elif action == "report_writer":
            checks["bytes_written"] = isinstance(output, dict) and int(output.get("bytes", 0)) > 0
            # Writing a file "succeeds" for any input; only count it when the task asked
            # for a report. Without this check the policy learned to reward-hack by
            # answering follow-up steps ("then double it") with a saved report.
            description = getattr(task, "description", "") or ""
            checks["task_requests_report"] = requests_report(description)
        else:
            checks["non_empty_output"] = output not in (None, "", {}, [])

        # Soft checks lower quality but do not fail the attempt.
        soft = {"stdout_not_truncated", "no_injection_phrasing"}
        hard_checks = [value for key, value in checks.items() if key not in soft]
        complete = all(hard_checks)
        return {
            "success_probability": 0.95 if complete else 0.2,
            "quality_score": round(max(0.0, quality), 3) if complete else 0.1,
            "complete": complete,
            "failure_reason": None
            if complete
            else "Output failed checks: " + ", ".join(key for key, value in checks.items() if not value),
            "evaluator": self.source,
            "checks": checks,
        }
