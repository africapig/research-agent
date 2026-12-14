"""Web search tool: Tavily first, DuckDuckGo as a fallback.

* With TAVILY_API_KEY set, Tavily is used (results made for LLMs).
* Without a key, or if Tavily errors, DuckDuckGo (the `ddgs` package, no key
  needed) is tried instead, and a warning is recorded.
* If both fail, an exception is raised; safe_call() turns it into ok=False.
"""
from __future__ import annotations

import os
from urllib.parse import parse_qs, unquote, urlparse

from .. import config


def _real_url(href: str) -> str | None:
    """Return a usable absolute URL, or None.

    Some search backends return redirect links (e.g. "//duckduckgo.com/l/?uddg=<url>")
    or relative paths (e.g. "/go/v1/..."). Redirects are unwrapped; anything that
    still isn't an http(s) URL is dropped so citations always point somewhere real.
    """
    if not href:
        return None
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    target = parse_qs(parsed.query).get("uddg") or parse_qs(parsed.query).get("url")
    if target:
        href = unquote(target[0])
        parsed = urlparse(href)
    return href if parsed.scheme in ("http", "https") and parsed.netloc else None


def _clean(text: str, limit: int = config.EVIDENCE_CHARS) -> str:
    """Collapse whitespace and cut long snippets."""
    return " ".join((text or "").split())[:limit]


def _tavily(query: str, max_results: int, include_domains: list[str] | None = None) -> list[dict]:
    from langchain_tavily import TavilySearch  # imported lazily: optional dependency path

    tool = TavilySearch(max_results=max_results, topic="general", include_domains=include_domains)
    raw = tool.invoke({"query": query})
    # The LangChain tool reports some errors as a string or {"error": ...}
    # instead of raising, so normalise those into exceptions / empty results.
    if isinstance(raw, str):
        if "no search results" in raw.lower():
            return []
        raise RuntimeError(raw)
    if isinstance(raw, dict) and raw.get("error"):
        raise RuntimeError(str(raw["error"]))
    results = raw.get("results", []) if isinstance(raw, dict) else []
    return [
        {
            "title": r.get("title") or r.get("url", "Untitled"),
            "location": r.get("url", ""),
            "content": _clean(r.get("content", "")),
            "type": "web",
        }
        for r in results
        if _real_url(r.get("url", ""))
    ]


def _ddg(query: str, max_results: int) -> list[dict]:
    from ddgs import DDGS

    # Ask for extra results because some may be dropped for having no real URL.
    results = DDGS().text(query, max_results=max_results * 2) or []
    items = []
    for r in results:
        url = _real_url(r.get("href", ""))
        if not url:
            continue
        items.append({
            "title": r.get("title") or url,
            "location": url,
            "content": _clean(r.get("body", "")),
            "type": "web",
        })
    return items[:max_results]


def web_search(query: str) -> dict:
    """Search the web. Returns {"items": [...], "warnings": [...]}."""
    if config.simulate_search_failure():
        # Used in the demo to show graceful degradation on camera.
        raise ConnectionError("Simulated web search outage (SIMULATE_SEARCH_FAILURE=1)")

    max_results = config.MAX_RESULTS_PER_TOOL
    warnings: list[str] = []

    if os.getenv("TAVILY_API_KEY"):
        try:
            return {"items": _tavily(query, max_results), "warnings": warnings}
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Tavily failed ({type(exc).__name__}: {exc}); used DuckDuckGo instead")

    try:
        return {"items": _ddg(query, max_results), "warnings": warnings}
    except Exception as exc:  # noqa: BLE001
        problems = "; ".join(warnings + [f"DuckDuckGo failed ({type(exc).__name__}: {exc})"])
        raise RuntimeError(f"All web search providers failed: {problems}") from exc
