"""Test doubles shared across test modules."""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

from backend.llm.provider import LLMError, LLMResult


class FakeLLM:
    """Deterministic stand-in for an LLM provider.

    ``routes`` maps a substring of the system prompt to either a list of
    replies (consumed in order; the last one repeats) or a callable that
    receives the prompt. Replies that are dicts/lists are serialized as JSON.
    """

    name = "fake"
    model = "fake-model"

    def __init__(self, routes: Dict[str, Any]):
        self.routes = routes
        self.calls: List[Dict[str, Any]] = []

    def complete(
        self,
        *,
        system: str,
        prompt: str,
        json_schema: Optional[Dict[str, Any]] = None,
        effort: str = "medium",
        max_tokens: int = 8000,
    ) -> LLMResult:
        self.calls.append({"system": system, "prompt": prompt, "schema": json_schema, "effort": effort})
        for marker, reply in self.routes.items():
            if marker in system:
                if callable(reply):
                    value = reply(prompt)
                elif isinstance(reply, list):
                    value = reply.pop(0) if len(reply) > 1 else reply[0]
                else:
                    value = reply
                if isinstance(value, Exception):
                    raise value
                text = value if isinstance(value, str) else json.dumps(value)
                return LLMResult(text=text, provider=self.name, model=self.model, input_tokens=12, output_tokens=7)
        raise LLMError(f"FakeLLM has no route for system prompt: {system[:60]!r}")


def make_router(handler: Callable[[Any], Any]):
    """Build an httpx MockTransport from a request -> response handler."""
    import httpx

    return httpx.MockTransport(handler)
