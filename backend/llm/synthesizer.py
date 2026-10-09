"""Final-answer synthesis grounded in verified task outputs."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from backend.llm.grounding import ungrounded_answer_numbers
from backend.llm.guardrails import UNTRUSTED_DATA_RULE, wrap_untrusted
from backend.llm.provider import LLMError, LLMProvider
from backend.llm.structured import UsageMeter, complete_text

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = f"""You write the final answer for the Darkrai agent runtime.
Answer the user's goal using only the verified task results provided. Cite results as [T1], [T2] by task number.
If a task failed or a part of the goal is unanswered, say so plainly instead of guessing.
Be concise: a direct answer first, then at most a few supporting lines. No preamble.
{UNTRUSTED_DATA_RULE}"""


def summarize_output(output: Any, limit: int = 600) -> str:
    """Human-readable rendering of a tool output for answers and reports."""
    if output is None:
        return ""
    if isinstance(output, dict):
        if "result" in output and len(output) == 1:
            return str(output["result"])
        if "stdout" in output:
            return str(output.get("stdout", "")).strip()[:limit]
        if "results" in output and isinstance(output["results"], list):
            lines = [
                f"{item.get('title', '')}: {item.get('snippet', '')} ({item.get('url', '')})"
                for item in output["results"][:3]
            ]
            return "\n".join(lines)[:limit]
        if "matches" in output and isinstance(output["matches"], list):
            top = output["matches"][:2]
            lines = [f"{item.get('document', '')} — {item.get('text', '')}" for item in top]
            # Lead with the single sentence that best supports the answer, when known.
            supported = [item for item in top if item.get("sentence")]
            if supported:
                best = max(supported, key=lambda item: float(item.get("sentence_score", 0.0)))
                lines.insert(0, f"{best['sentence']} ({best.get('document', '')})")
            return "\n".join(lines)[:limit]
        if "text" in output:
            return str(output.get("title") or output.get("url") or "") + ": " + str(output["text"])[:limit]
        if "path" in output:
            return f"saved to {output['path']}"
    text = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, default=str)
    return text[:limit]


class AnswerSynthesizer:
    def __init__(self, llm: Optional[LLMProvider] = None):
        self.llm = llm
        self.meter: Optional[UsageMeter] = None
        self.last_source = "template"

    @staticmethod
    def template_answer(goal: str, task_results: List[Dict[str, Any]]) -> str:
        if not task_results:
            return "No tasks were planned for this goal."
        lines = []
        for index, item in enumerate(task_results, start=1):
            if item["status"] == "success":
                lines.append(f"[T{index}] {item['description']}: {summarize_output(item['output'])}")
            else:
                reason = item.get("error") or "no verified result"
                lines.append(f"[T{index}] {item['description']}: not completed ({reason})")
        succeeded = sum(item["status"] == "success" for item in task_results)
        header = (
            "All tasks completed with verified results."
            if succeeded == len(task_results)
            else f"{succeeded} of {len(task_results)} tasks completed with verified results."
        )
        return header + "\n" + "\n".join(lines)

    def answer(self, goal: str, task_results: List[Dict[str, Any]]) -> str:
        if self.llm is None or not any(item["status"] == "success" for item in task_results):
            self.last_source = "template"
            return self.template_answer(goal, task_results)
        evidence = "\n".join(
            f"T{index} ({item['status']}): {item['description']}\n"
            + wrap_untrusted(
                f"T{index}_output", item.get("output") if item["status"] == "success" else item.get("error")
            )
            for index, item in enumerate(task_results, start=1)
        )
        try:
            text = complete_text(
                self.llm,
                purpose="answer",
                system=SYSTEM_PROMPT,
                prompt=f"Goal: {goal}\n\nTask results:\n{evidence}",
                effort="low",
                meter=self.meter,
            )
            if text:
                evidence_texts = [
                    json.dumps(item.get("output"), default=str) for item in task_results if item["status"] == "success"
                ]
                evidence_texts += [item["description"] for item in task_results]
                ungrounded = ungrounded_answer_numbers(text, evidence_texts, goal)
                if not ungrounded:
                    self.last_source = "llm"
                    return text
                # The answer states a number no verified output contains: say only what was verified.
                logger.warning("LLM answer rejected; numbers %s are not in any verified output", ungrounded)
                self.last_source = "template_ungrounded"
                return self.template_answer(goal, task_results)
        except LLMError as exc:
            logger.warning("Answer synthesis fell back to template: %s", exc)
        self.last_source = "template"
        return self.template_answer(goal, task_results)
