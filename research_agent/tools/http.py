"""Tiny HTTP helper for tools that call free public APIs (arXiv, Wikipedia).

Uses only Python's standard library, so no extra packages are needed.
Errors (timeouts, HTTP 4xx/5xx, no network) are raised and then caught by
safe_call(), which turns them into ToolResult(ok=False).
"""
from __future__ import annotations

from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .. import config

# Wikipedia and arXiv ask clients to identify themselves with a User-Agent.
USER_AGENT = "research-agent/1.0 (LangGraph research assistant; educational project)"


def http_get(url: str, params: dict, timeout: float | None = None) -> str:
    """GET url?params and return the response body as text."""
    request = Request(f"{url}?{urlencode(params)}", headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=timeout or config.TOOL_TIMEOUT_S) as response:
        return response.read().decode("utf-8", errors="replace")


def clean_text(text: str, limit: int | None = None) -> str:
    """Collapse whitespace and cut long text to the evidence size limit."""
    return " ".join((text or "").split())[: limit or config.EVIDENCE_CHARS]
