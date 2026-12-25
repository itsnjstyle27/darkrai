"""Turn a verified tool output into an answer a person would give, plus the parts the interface shows.

Every answer states what it is an answer to ("Total revenue where region is
South is 7,720,000"), so a misreading is visible instead of silent.
"""

from __future__ import annotations

import ast
import re
from typing import Any, Dict, List, Optional, Tuple

from backend.agent.understanding.table_query import (
    NO_ROWS,
    DatasetQuery,
    describe,
    display,
    period_label,
    plural,
)
from backend.documents.relevance import best_passage, content_terms

MAX_ROWS = 200
SHORT_PASSAGE = 320  # characters; a passage this short can be the answer to a question about its topic
_SPECIFIC = re.compile(r"\b(?:how|when|who|where|which|can|does|do|is|are|may|must|should)\b|\?")
_FAILURES = [
    (r"covers_question_terms|supporting_sentence|relevant_passage|No matching passages|has_results", "not_found"),
    (r"timed? ?out|connection|network|unreachable|temporarily|rate limit", "offline"),
]


def number_text(value: Any) -> str:
    """1234567.0 -> "1,234,567"; 8.266666 -> "8.27"; 0.0333 -> "0.0333"."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    if float(value).is_integer() and abs(value) < 1e15:
        return f"{int(value):,}"
    digits = 2 if abs(value) >= 1 else 4
    text = f"{value:,.{digits}f}".rstrip("0").rstrip(".")
    return text if text not in ("0", "-0") else f"{value:.4g}"


def worked_out(expression: str) -> str:
    """A calculator expression the way it is written on paper."""
    text = re.sub(r"\s*\*\*\s*", "^", expression)
    return "Worked out " + text.replace(" * ", " \u00d7 ").replace(" / ", " \u00f7 ")


def _parse(stdout: str) -> Any:
    try:
        return ast.literal_eval(stdout)
    except (ValueError, SyntaxError):
        return stdout


def _natural(name: str) -> List[Tuple[int, float, str]]:
    """A sorting key that reads numbers as numbers: "Town 2" before "Town 10"."""
    return [(0, float(part), "") if part.isdecimal() else (1, 0.0, part) for part in re.split(r"(\d+)", name) if part]


def _lower_first(text: str) -> str:
    return text[:1].lower() + text[1:]


def _measure_text(query: DatasetQuery) -> str:
    return {"mean": "average ", "sum": "total "}.get(query.reducer or "", "") + display(query.target or "")


def _table_answer(query: DatasetQuery, stdout: str) -> Dict[str, Any]:
    title = describe(query)
    percent = "%" if query.op == "share" else ""
    if stdout == NO_ROWS:
        return {"kind": "text", "text": f"Nothing in {display(query.dataset)} matches that."}
    if stdout.endswith("[output truncated]"):
        return {"kind": "text", "text": f"{title}: too many to show. Ask for the top 10, or for one of them."}
    value = _parse(stdout)
    if query.op == "record" and isinstance(value, dict):
        fields = [{"label": display(str(k)), "value": v} for k, v in value.items()]
        named = ", ".join(f"{item['label']} {number_text(item['value'])}" for item in fields)
        return {"kind": "record", "text": f"{title}: {named}.", "title": title, "fields": fields}
    if query.label and query.group and isinstance(value, dict):
        rows = []
        for group, found in value.items():
            name, _, score = str(found).rpartition(": ")
            rows.append({"label": str(group), "name": name, "value": _parse(score)})
        listed = "; ".join(f"{row['label']}: {row['name']} ({number_text(row['value'])})" for row in rows)
        return {"kind": "table", "text": f"{title}: {listed}.", "title": title, "rows": rows}
    if isinstance(value, dict):
        label = period_label if query.period_group else str
        found = [(str(k), v) for k, v in value.items() if k != "Difference"]
        if query.op != "top_k":  # the program sorts names as text, which puts "Town 10" before "Town 2"
            found.sort(key=lambda item: _natural(item[0]))
        rows = [{"label": label(k), "value": v} for k, v in found[:MAX_ROWS]]
        if len(found) > MAX_ROWS:
            title += f" (the first {MAX_ROWS} of {len(found)})"
        listed = ", ".join(f"{row['label']} {number_text(row['value'])}{percent}" for row in rows)
        text = f"{title}: {listed}."
        result: Dict[str, Any] = {"kind": "table", "text": text, "title": title, "rows": rows, "unit": percent}
        if "Difference" in value:
            result["text"] = f"The difference is {number_text(value['Difference'])}. {text}"
            result["headline"] = number_text(value["Difference"])
        return result
    if isinstance(value, list):
        items = [number_text(item) for item in value][:MAX_ROWS]
        what = plural(display(query.label or query.group or query.target or "value"))
        text = f"{len(items)} {what if len(items) != 1 else display(query.label or query.group or 'value')}: {', '.join(items)}."
        if len(value) > MAX_ROWS:
            title += f" (only the first {MAX_ROWS})"
            text = f"More than {MAX_ROWS} {what}. The first {MAX_ROWS}: {', '.join(items)}."
        return {"kind": "list", "text": text if items else "None.", "title": title, "items": items}
    if query.label and ": " in stdout:
        name, _, score = stdout.rpartition(": ")
        measure = _measure_text(query) if query.target else f"{display(query.dataset)} rows"
        verb = "tie with" if ", " in name else "with"
        return {
            "kind": "name",
            "text": f"{name}, {verb} {measure} {number_text(_parse(score))}.",
            "headline": name,
            "detail": f"{measure} {number_text(_parse(score))}",
            "title": title,
        }
    shown = f"{number_text(value)}{percent}"
    return {"kind": "number", "text": f"{title} is {shown}.", "headline": shown, "title": title, "value": value}


def _passage_parts(match: Dict[str, Any]) -> Tuple[str, str]:
    head, _, body = str(match.get("text", "")).partition("\n")
    return (head.split(" > ", 1)[1] if " > " in head else "", body) if body else ("", head)


def _document_answer(matches: List[Dict[str, Any]], question: str) -> Dict[str, Any]:
    best = best_passage(matches)
    section, body = _passage_parts(best)
    text = str(best.get("sentence") or body).strip()
    if len(body) <= SHORT_PASSAGE and not _SPECIFIC.search(question.lower()) and len(content_terms(question)) <= 3:
        text = " ".join(body.split())  # "learning budget" asks about the topic, not for one fact of it
    return {
        "kind": "passage",
        "text": text,
        "passage": body.strip(),
        "source": {"document": best.get("document", ""), "section": section},
    }


def build_answer(output: Any, understanding: Optional[Dict[str, Any]], question: str = "") -> Dict[str, Any]:
    """The answer for one verified task: a sentence and the structured parts behind it."""
    details = understanding or {}
    query = DatasetQuery.from_dict(details["query"]) if details.get("query") else None
    if isinstance(output, dict) and "result" in output:
        value = output["result"]
        # "What percent is 30 of 120?" is worked out as 30 / 120 * 100, so the answer is a percentage.
        asks_percent = re.search(r"percent|per cent|%", question.lower()) and not re.search(r"\d\s*(?:%|per)", question)
        shown = number_text(value) + ("%" if asks_percent else "")
        return {"kind": "number", "text": shown, "headline": shown, "value": value}
    if isinstance(output, dict) and "stdout" in output:
        stdout = str(output["stdout"]).strip()
        if query is not None:
            return {**_table_answer(query, stdout), "source": {"document": query.dataset}}
        value = _parse(stdout)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return {"kind": "number", "text": number_text(value), "headline": number_text(value), "value": value}
        if isinstance(value, list):
            items = [number_text(item) for item in value][:MAX_ROWS]
            return {"kind": "list", "text": ", ".join(items) or "None.", "items": items}
        if isinstance(value, bool):
            return {"kind": "text", "text": "Yes." if value else "No."}
        return {"kind": "text", "text": stdout}
    if isinstance(output, dict) and output.get("matches"):
        return _document_answer(output["matches"], question)
    if isinstance(output, dict) and output.get("results"):
        top = output["results"][0]
        source = {"document": top.get("title", ""), "url": top.get("url", "")}
        return {"kind": "passage", "text": top.get("snippet", "") or top.get("title", ""), "source": source}
    if isinstance(output, dict) and output.get("path"):
        return {"kind": "file", "text": f"Saved the report as {output.get('filename') or output['path']}.", **output}
    from backend.llm.synthesizer import summarize_output

    return {"kind": "text", "text": summarize_output(output)}


def explain_failure(error: Optional[str], reason: str, has_files: bool, has_closest: bool = False) -> str:
    """Why there is no answer, in words that help the user ask a better question."""
    text = error or ""
    if text.startswith("Not approved"):
        return "You did not approve that step, so I did not do it."
    clarify = re.search(r"Needs clarification: (.+)$", text)
    if clarify:
        return f"I cannot answer that without knowing this: {clarify.group(1)}"
    if has_closest:
        why = reason or "I could not find a clear answer to that."
        return f"{why} This is the closest passage in your documents:"
    if reason:
        return reason
    kind = next((name for pattern, name in _FAILURES if re.search(pattern, text, re.IGNORECASE)), None)
    if kind == "offline":
        return "I could not reach the web to look that up."
    if not has_files:
        return "I could not answer that. Upload a file it is about, or ask me to work out a sum."
    return "I could not find an answer to that in your files, so I would rather not guess."
