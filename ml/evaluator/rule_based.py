"""Evidence-based evaluator used when no fine-tuned evaluator is configured.

It judges an attempt only from the normalized observation, never from the
actor's own claim of success, and reports which checks drove the verdict.
"""

import math
from typing import Any, Dict

from backend.agent.executor.argument_builder import requests_report
from backend.documents.relevance import (
    COVERAGE_THRESHOLD,
    PASSAGE_THRESHOLD,
    SENTENCE_THRESHOLD,
    question_coverage,
    text_coverage,
)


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
            # Search, like retrieval, always returns something. With network access on, "What is
            # the Wi-Fi password for the office?" was "verified" by the Wikipedia article on
            # Wi-Fi Protected Access (coverage 0.00). The top result, which the answer reports,
            # must mention the question's content words, as passages must (relevance.py).
            top = results[0] if results else {}
            question = getattr(task, "description", "") or ""
            checks["covers_question_terms"] = bool(results) and (
                text_coverage(question, f"{top.get('title', '')} {top.get('snippet', '')}") >= COVERAGE_THRESHOLD
            )
        elif action == "document_search":
            matches = output.get("matches", []) if isinstance(output, dict) else []
            checks["has_passages"] = bool(matches)
            best = max((float(item.get("score", 0.0)) for item in matches), default=0.0)
            # Retrieval always returns *something*, and an on-topic passage is not an answer:
            # "What is the dress code?" retrieves the working-hours section. Three calibrated
            # signals must agree (see backend/documents/relevance.py).
            question = getattr(task, "description", "") or ""
            checks["relevant_passage"] = best >= PASSAGE_THRESHOLD
            checks["covers_question_terms"] = bool(matches) and (
                question_coverage(question, str(matches[0].get("text", ""))) >= COVERAGE_THRESHOLD
            )
            sentence_scores = [float(item["sentence_score"]) for item in matches[:2] if "sentence_score" in item]
            if sentence_scores:
                checks["supporting_sentence"] = max(sentence_scores) >= SENTENCE_THRESHOLD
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
