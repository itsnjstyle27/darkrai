"""Evidence-based evaluator used when no fine-tuned evaluator is configured.

It judges an attempt only from the normalized observation, never from the
actor's own claim of success, and reports which checks drove the verdict.
"""

import math
from typing import Any, Dict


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
            # Low similarity means the documents probably do not answer the question.
            checks["relevant_passage"] = best >= 0.25
            if best < 0.4:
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
