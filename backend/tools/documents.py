"""Retrieval over uploaded documents, and approval-gated report writing."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.config.paths import data_path
from backend.documents.store import DocumentStore
from backend.tools.base import BaseTool, ToolResult


class DocumentSearchTool(BaseTool):
    def __init__(self, store: DocumentStore):
        self.store = store

    @property
    def tool_id(self) -> str:
        return "document_search"

    @property
    def name(self) -> str:
        return "Document Search"

    @property
    def description(self) -> str:
        return "Semantic search over the user's uploaded documents; returns the best-matching passages with sources."

    @property
    def usage_hint(self) -> str:
        return "Questions about the content of uploaded files (policies, manuals, notes, reports)."

    @property
    def category(self) -> str:
        return "documents"

    @property
    def permissions(self) -> List[str]:
        return ["documents:read"]

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 2, "maxLength": 500},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 8},
                "document": {"type": "string", "maxLength": 200, "description": "Restrict to one document by name"},
            },
            "required": ["query"],
            "additionalProperties": False,
        }

    @property
    def output_schema(self) -> Dict[str, Any]:
        match = {
            "type": "object",
            "properties": {
                "document": {"type": "string"},
                "document_id": {"type": "string"},
                "chunk_index": {"type": "integer"},
                "text": {"type": "string"},
                "score": {"type": "number"},
                "sentence": {"type": "string", "description": "Best-supporting sentence of the passage"},
                "sentence_score": {"type": "number"},
            },
            "required": ["document", "document_id", "chunk_index", "text", "score"],
        }
        return {
            "type": "object",
            "properties": {"matches": {"type": "array", "items": match, "minItems": 1}},
            "required": ["matches"],
            "additionalProperties": False,
        }

    def execute(self, **kwargs) -> ToolResult:
        start = time.time()
        if not self.store.has_documents():
            return ToolResult(
                status="error",
                output=None,
                error="No documents have been uploaded yet.",
                execution_time=time.time() - start,
            )
        matches = self.store.search(
            str(kwargs["query"]), top_k=int(kwargs.get("top_k") or 3), document=kwargs.get("document")
        )
        if not matches:
            return ToolResult(status="error", output=None, error="No matching passages found.", execution_time=0.0)
        return ToolResult(status="success", output={"matches": matches}, execution_time=time.time() - start)


class ReportWriterTool(BaseTool):
    """Writes a Markdown report into the sandboxed workspace. Requires human approval."""

    def __init__(self, workspace_dir: Optional[str] = None):
        self.reports_dir = Path(workspace_dir or data_path("workspace", "reports")).resolve()
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    @property
    def tool_id(self) -> str:
        return "report_writer"

    @property
    def name(self) -> str:
        return "Report Writer"

    @property
    def description(self) -> str:
        return "Saves a Markdown report of results to the workspace (requires your approval before writing)."

    @property
    def usage_hint(self) -> str:
        return "Only when the goal explicitly asks to save, export, or write a report/file of the results."

    @property
    def category(self) -> str:
        return "output"

    @property
    def permissions(self) -> List[str]:
        return ["workspace:write"]

    @property
    def requires_approval(self) -> bool:
        return True

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "title": {"type": "string", "minLength": 1, "maxLength": 120},
                "content": {"type": "string", "minLength": 1, "maxLength": 50_000},
                "filename": {"type": "string", "pattern": "^[A-Za-z0-9_-]{1,60}$"},
            },
            "required": ["title", "content"],
            "additionalProperties": False,
        }

    @property
    def output_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {"path": {"type": "string"}, "filename": {"type": "string"}, "bytes": {"type": "integer"}},
            "required": ["path", "filename", "bytes"],
            "additionalProperties": False,
        }

    def execute(self, **kwargs) -> ToolResult:
        start = time.time()
        title = str(kwargs["title"]).strip()
        stem = kwargs.get("filename") or re.sub(r"[^A-Za-z0-9]+", "-", title.lower()).strip("-")[:60] or "report"
        path = (self.reports_dir / f"{stem}.md").resolve()
        counter = 2
        while path.exists():
            path = (self.reports_dir / f"{stem}-{counter}.md").resolve()
            counter += 1
        if self.reports_dir not in path.parents:
            return ToolResult(
                status="error", output=None, error="Report path escapes the workspace.", execution_time=0.0
            )
        document = f"# {title}\n\n{str(kwargs['content']).strip()}\n"
        path.write_text(document, encoding="utf-8")
        return ToolResult(
            status="success",
            output={"path": str(path), "filename": path.name, "bytes": len(document.encode("utf-8"))},
            execution_time=time.time() - start,
        )
