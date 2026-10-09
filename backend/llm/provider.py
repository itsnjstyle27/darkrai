"""Pluggable LLM providers.

Darkrai never requires an LLM: every component that uses one has a
deterministic fallback. A provider is enabled explicitly with
``DARKRAI_LLM_PROVIDER``:

* ``anthropic`` — Claude through the official Anthropic SDK
  (``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile; model
  ``DARKRAI_LLM_MODEL``, default ``claude-opus-5-5``).
* ``ollama`` — a local model served by Ollama (free, offline;
  ``DARKRAI_LLM_BASE_URL`` default ``http://localhost:11434``, model
  ``DARKRAI_LLM_MODEL`` default ``qwen2.5:7b-instruct``).
* ``none`` (default) — rule-based components only.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Protocol

import httpx

logger = logging.getLogger(__name__)

DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b-instruct"
# Models that accept server-side refusal fallback with the "default" routing mode.
_FALLBACK_CAPABLE = {"claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}


class LLMError(RuntimeError):
    """The provider could not produce a usable completion (network, API, or parse failure)."""


class LLMRefusal(LLMError):
    """The model declined the request (``stop_reason == "refusal"``)."""


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0

    def usage(self) -> Dict[str, Any]:
        data = asdict(self)
        data.pop("text")
        return data


class LLMProvider(Protocol):
    name: str
    model: str

    def complete(
        self,
        *,
        system: str,
        prompt: str,
        json_schema: Optional[Dict[str, Any]] = None,
        effort: str = "medium",
        max_tokens: int = 8000,
    ) -> LLMResult: ...


class AnthropicProvider:
    """Claude via the official SDK, with structured outputs and refusal fallback."""

    name = "anthropic"

    def __init__(self, model: Optional[str] = None, client: Any = None, timeout_s: float = 120.0):
        import anthropic

        self._anthropic = anthropic
        self.model = model or DEFAULT_ANTHROPIC_MODEL
        self.client = client or anthropic.Anthropic(timeout=timeout_s, max_retries=2)

    def complete(
        self,
        *,
        system: str,
        prompt: str,
        json_schema: Optional[Dict[str, Any]] = None,
        effort: str = "medium",
        max_tokens: int = 8000,
    ) -> LLMResult:
        anthropic = self._anthropic
        output_config: Dict[str, Any] = {"effort": effort}
        if json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        request: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": output_config,
        }
        started = time.perf_counter()
        try:
            if self.model in _FALLBACK_CAPABLE:
                # On a safety-classifier decline, the API re-runs the request on the
                # recommended fallback model instead of returning the refusal.
                response = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **request
                )
            else:
                response = self.client.messages.create(**request)
        except anthropic.RateLimitError as exc:
            raise LLMError(f"Anthropic rate limit: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"Could not reach the Anthropic API: {exc}") from exc

        if response.stop_reason == "refusal":
            category = getattr(getattr(response, "stop_details", None), "category", None)
            raise LLMRefusal(f"Model declined the request (category: {category or 'unspecified'})")
        if response.stop_reason == "max_tokens":
            raise LLMError("Completion was cut off at max_tokens")
        text = "".join(block.text for block in response.content if block.type == "text")
        usage = response.usage
        return LLMResult(
            text=text,
            provider=self.name,
            model=getattr(response, "model", self.model),
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            latency_ms=(time.perf_counter() - started) * 1000,
        )


class OllamaProvider:
    """A local model through Ollama's native chat API (structured output via ``format``)."""

    name = "ollama"

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_s: float = 180.0,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        self.model = model or DEFAULT_OLLAMA_MODEL
        self.base_url = (base_url or "http://localhost:11434").rstrip("/")
        self._client = httpx.Client(timeout=timeout_s, transport=transport)

    def complete(
        self,
        *,
        system: str,
        prompt: str,
        json_schema: Optional[Dict[str, Any]] = None,
        effort: str = "medium",
        max_tokens: int = 8000,
    ) -> LLMResult:
        payload: Dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "options": {"temperature": 0, "num_predict": max_tokens},
        }
        if json_schema is not None:
            payload["format"] = json_schema
        started = time.perf_counter()
        try:
            response = self._client.post(f"{self.base_url}/api/chat", json=payload)
            response.raise_for_status()
            body = response.json()
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"Ollama returned {exc.response.status_code}: {exc.response.text[:300]}") from exc
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            raise LLMError(f"Could not reach Ollama at {self.base_url}: {exc}") from exc
        return LLMResult(
            text=str((body.get("message") or {}).get("content", "")),
            provider=self.name,
            model=str(body.get("model", self.model)),
            input_tokens=int(body.get("prompt_eval_count") or 0),
            output_tokens=int(body.get("eval_count") or 0),
            latency_ms=(time.perf_counter() - started) * 1000,
        )


def get_llm_provider() -> Optional[LLMProvider]:
    """Build the configured provider, or ``None`` when no LLM is enabled."""
    choice = (os.getenv("DARKRAI_LLM_PROVIDER") or "none").strip().lower()
    model = os.getenv("DARKRAI_LLM_MODEL") or None
    if choice in ("", "none", "off", "disabled"):
        return None
    if choice == "anthropic":
        return AnthropicProvider(model=model)
    if choice == "ollama":
        # Local models on a CPU can need minutes for one long answer.
        timeout = float(os.getenv("DARKRAI_LLM_TIMEOUT_S") or 180)
        return OllamaProvider(model=model, base_url=os.getenv("DARKRAI_LLM_BASE_URL"), timeout_s=timeout)
    logger.warning("Unknown DARKRAI_LLM_PROVIDER %r; continuing without an LLM", choice)
    return None
