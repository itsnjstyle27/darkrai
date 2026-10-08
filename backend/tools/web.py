"""Network tools: web search and safe page fetching.

``web_search`` uses Tavily when ``TAVILY_API_KEY`` is set and otherwise the
public Wikipedia API (no key required). ``web_fetch`` downloads one public
page with SSRF protection (no private/loopback/link-local targets, re-checked
on every redirect), size and type limits, and HTML-to-text extraction. Fetched
text is flagged for prompt-injection phrasing before it can reach a model.
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import time
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional
from urllib.parse import quote, urljoin, urlparse

import httpx

from backend.llm.guardrails import scan_for_injection
from backend.tools.base import BaseTool, ToolResult

# Wikimedia rejects generic library agents; set DARKRAI_HTTP_USER_AGENT to add your contact details.
USER_AGENT = (
    os.getenv("DARKRAI_HTTP_USER_AGENT") or "DarkraiAgent/0.2 (educational agent runtime; self-hosted) httpx/0.28"
)
_TAG = re.compile(r"<[^>]+>")


def _clean_snippet(text: str) -> str:
    return re.sub(r"\s+", " ", _TAG.sub("", text or "")).strip()


class WebSearchTool(BaseTool):
    def __init__(self, transport: Optional[httpx.BaseTransport] = None, timeout_s: float = 8.0):
        self._client = httpx.Client(timeout=timeout_s, transport=transport, headers={"User-Agent": USER_AGENT})

    @property
    def tool_id(self) -> str:
        return "web_search"

    @property
    def name(self) -> str:
        return "Web Search"

    @property
    def description(self) -> str:
        return "Searches the web (Wikipedia by default) for facts and returns titles, URLs, and snippets."

    @property
    def usage_hint(self) -> str:
        return "Factual or general-knowledge questions about the world (people, places, definitions, events)."

    @property
    def category(self) -> str:
        return "knowledge"

    @property
    def permissions(self) -> List[str]:
        return ["network"]

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 2, "maxLength": 300, "description": "Search query"},
                "max_results": {"type": "integer", "minimum": 1, "maximum": 8},
            },
            "required": ["query"],
            "additionalProperties": False,
        }

    @property
    def output_schema(self) -> Dict[str, Any]:
        result = {
            "type": "object",
            "properties": {"title": {"type": "string"}, "url": {"type": "string"}, "snippet": {"type": "string"}},
            "required": ["title", "url", "snippet"],
        }
        return {
            "type": "object",
            "properties": {"backend": {"type": "string"}, "results": {"type": "array", "items": result}},
            "required": ["backend", "results"],
            "additionalProperties": False,
        }

    def _tavily(self, query: str, limit: int, key: str) -> List[Dict[str, str]]:
        response = self._client.post(
            "https://api.tavily.com/search",
            headers={"Authorization": f"Bearer {key}"},
            json={"query": query, "max_results": limit, "search_depth": "basic"},
        )
        response.raise_for_status()
        return [
            {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "snippet": _clean_snippet(item.get("content", "")),
            }
            for item in response.json().get("results", [])[:limit]
        ]

    def _wikipedia(self, query: str, limit: int) -> List[Dict[str, str]]:
        response = self._client.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "query", "list": "search", "srsearch": query, "srlimit": limit, "format": "json"},
        )
        response.raise_for_status()
        hits = response.json().get("query", {}).get("search", [])
        results = [
            {
                "title": hit["title"],
                "url": "https://en.wikipedia.org/wiki/" + quote(hit["title"].replace(" ", "_")),
                "snippet": _clean_snippet(hit.get("snippet", "")),
            }
            for hit in hits
        ]
        if results:
            # The page summary is far more informative than the search snippet.
            summary = self._client.get(
                "https://en.wikipedia.org/api/rest_v1/page/summary/" + quote(hits[0]["title"].replace(" ", "_"))
            )
            if summary.status_code == 200:
                extract = summary.json().get("extract")
                if extract:
                    results[0]["snippet"] = extract
        return results

    def execute(self, **kwargs) -> ToolResult:
        start = time.time()
        query = str(kwargs.get("query", "")).strip()
        limit = int(kwargs.get("max_results") or 5)
        key = os.getenv("TAVILY_API_KEY")
        try:
            results = self._tavily(query, limit, key) if key else self._wikipedia(query, limit)
        except httpx.HTTPStatusError as exc:
            message = f"Search failed: HTTP {exc.response.status_code} from {exc.request.url.host}."
            if not key and exc.response.status_code in (403, 429):
                message += (
                    " Wikimedia requires a User-Agent with contact details: set DARKRAI_HTTP_USER_AGENT to "
                    "'YourApp/1.0 (you@example.com)', or set TAVILY_API_KEY to use Tavily search."
                )
            return ToolResult(status="error", output=None, error=message, execution_time=time.time() - start)
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            return ToolResult(
                status="error", output=None, error=f"Search failed: {exc}", execution_time=time.time() - start
            )
        if not results:
            return ToolResult(
                status="error", output=None, error=f"No results for {query!r}.", execution_time=time.time() - start
            )
        return ToolResult(
            status="success",
            output={"backend": "tavily" if key else "wikipedia", "results": results},
            execution_time=time.time() - start,
        )


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg", "head", "nav", "footer", "form"}

    def __init__(self):
        super().__init__()
        self.parts: List[str] = []
        self.title = ""
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1
        if tag == "title":
            self._in_title = True
        if tag in {"p", "br", "li", "h1", "h2", "h3", "h4", "tr", "div"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip_depth:
            self.parts.append(data)

    def text(self) -> str:
        joined = "".join(self.parts)
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in joined.splitlines()]
        return "\n".join(line for line in lines if line)


class UnsafeURLError(ValueError):
    pass


def ensure_public_url(url: str) -> None:
    """Reject non-HTTP schemes and hosts that resolve to private or special addresses."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise UnsafeURLError("Only absolute http(s) URLs are allowed.")
    if os.getenv("DARKRAI_ALLOW_PRIVATE_FETCH") == "1":
        return
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise UnsafeURLError(f"Could not resolve {parsed.hostname}") from exc
    for info in infos:
        address = ipaddress.ip_address(info[4][0])
        if (
            address.is_private
            or address.is_loopback
            or address.is_link_local
            or address.is_reserved
            or address.is_multicast
            or address.is_unspecified
        ):
            raise UnsafeURLError(f"{parsed.hostname} resolves to a non-public address ({address}).")


class WebFetchTool(BaseTool):
    MAX_BYTES = 2_000_000
    MAX_TEXT_CHARS = 12_000
    MAX_REDIRECTS = 3
    ALLOWED_TYPES = ("text/html", "text/plain", "application/json", "application/xhtml+xml")

    def __init__(self, transport: Optional[httpx.BaseTransport] = None, timeout_s: float = 10.0):
        self._client = httpx.Client(
            timeout=timeout_s, transport=transport, follow_redirects=False, headers={"User-Agent": USER_AGENT}
        )

    @property
    def tool_id(self) -> str:
        return "web_fetch"

    @property
    def name(self) -> str:
        return "Web Page Reader"

    @property
    def description(self) -> str:
        return "Downloads one public web page and returns its readable text (SSRF-protected, size-limited)."

    @property
    def usage_hint(self) -> str:
        return "Reading the content of a specific URL, usually one found by web_search."

    @property
    def category(self) -> str:
        return "knowledge"

    @property
    def permissions(self) -> List[str]:
        return ["network"]

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {"url": {"type": "string", "minLength": 8, "maxLength": 2000, "pattern": "^https?://"}},
            "required": ["url"],
            "additionalProperties": False,
        }

    @property
    def output_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "title": {"type": "string"},
                "text": {"type": "string"},
                "truncated": {"type": "boolean"},
                "injection_flags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["url", "title", "text", "truncated", "injection_flags"],
            "additionalProperties": False,
        }

    def execute(self, **kwargs) -> ToolResult:
        start = time.time()
        url = str(kwargs.get("url", ""))
        try:
            for _ in range(self.MAX_REDIRECTS + 1):
                ensure_public_url(url)
                with self._client.stream("GET", url) as response:
                    if response.is_redirect:
                        url = urljoin(url, response.headers.get("location", ""))
                        continue
                    response.raise_for_status()
                    content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
                    if content_type and not content_type.startswith(self.ALLOWED_TYPES):
                        raise UnsafeURLError(f"Unsupported content type {content_type!r}.")
                    body = bytearray()
                    for chunk in response.iter_bytes():
                        body.extend(chunk)
                        if len(body) > self.MAX_BYTES:
                            raise UnsafeURLError("Page exceeds the 2 MB download limit.")
                    encoding = response.encoding or "utf-8"
                    break
            else:
                raise UnsafeURLError("Too many redirects.")
        except (UnsafeURLError, httpx.HTTPError) as exc:
            return ToolResult(
                status="error", output=None, error=f"Fetch failed: {exc}", execution_time=time.time() - start
            )

        raw = bytes(body).decode(encoding, errors="replace")
        if content_type.startswith(("text/html", "application/xhtml")) or "<html" in raw[:500].lower():
            extractor = _TextExtractor()
            extractor.feed(raw)
            title, text = extractor.title.strip(), extractor.text()
        else:
            title, text = "", raw.strip()
        truncated = len(text) > self.MAX_TEXT_CHARS
        text = text[: self.MAX_TEXT_CHARS]
        return ToolResult(
            status="success",
            output={
                "url": url,
                "title": title or url,
                "text": text,
                "truncated": truncated,
                "injection_flags": scan_for_injection(text),
            },
            execution_time=time.time() - start,
        )
