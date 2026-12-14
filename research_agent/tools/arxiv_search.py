"""arXiv search tool: finds academic papers (free, no API key).

Calls the public arXiv API, which returns an Atom (XML) feed. Each paper
becomes one evidence item: title, first authors, year and abstract, linked to
the paper's abstract page on arxiv.org.

Query strategy: arXiv's search is strict, so the query is turned into
keywords that must ALL match ("all:warehouse AND all:robots ..."). If nothing
matches and there are more than 3 keywords, it retries with only the first 3,
and records a warning so the user can see the search was relaxed.

Being a good API citizen (arXiv's terms: at most one request every three
seconds, one connection at a time):
* requests go through one lock and are spaced at least MIN_INTERVAL_S apart;
* a 429/503 answer is retried once, after the server's Retry-After (capped);
* identical searches are answered from a small in-memory cache.
If the API is still unavailable (rate-limited, down, timing out), the tool
falls back to a web search limited to arxiv.org (Tavily, else DuckDuckGo),
so the user still gets real arXiv papers, and a warning says so.
"""
from __future__ import annotations

import re
import threading
import time
import xml.etree.ElementTree as ET
from collections import OrderedDict
from urllib.error import HTTPError
from urllib.parse import urlparse

from .. import config
from .http import clean_text, http_get

API_URL = "https://export.arxiv.org/api/query"
MIN_INTERVAL_S = 3.0          # arXiv asks for at most one request every 3 seconds
HTTP_TIMEOUT_S = 15.0         # per request; the whole tool may take longer (see registry)
MAX_RETRY_WAIT_S = 10.0       # cap on Retry-After
_ATOM = {"a": "http://www.w3.org/2005/Atom"}
_STOPWORDS = {
    "a", "an", "and", "are", "as", "about", "at", "be", "by", "for", "from", "how", "in", "into",
    "is", "it", "of", "on", "or", "paper", "papers", "recent", "research", "study", "studies",
    "the", "to", "what", "which", "with", "find", "latest",
}

_lock = threading.Lock()      # one connection at a time
_last_request = 0.0
_cache: OrderedDict[str, str] = OrderedDict()
_CACHE_SIZE = 64


class ArxivUnavailable(RuntimeError):
    """The arXiv API could not be used right now (rate limit, outage, timeout)."""


def _fetch(params: dict) -> str:
    """Network call, kept separate so tests can replace it."""
    return http_get(API_URL, params, timeout=HTTP_TIMEOUT_S)


def _sleep(seconds: float) -> None:
    time.sleep(seconds)  # separate function so tests can skip real waiting


def _polite_fetch(params: dict) -> str:
    """_fetch with caching, 3-second spacing, one connection, and one retry on 429/503."""
    global _last_request
    key = repr(sorted(params.items()))
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]

    with _lock:
        for attempt in (1, 2):
            wait = _last_request + MIN_INTERVAL_S - time.monotonic()
            if wait > 0:
                _sleep(wait)
            try:
                body = _fetch(params)
                break
            except HTTPError as exc:
                if exc.code in (429, 503) and attempt == 1:
                    retry_after = (exc.headers or {}).get("Retry-After", "") if exc.headers else ""
                    delay = float(retry_after) if str(retry_after).isdigit() else 5.0
                    _sleep(min(delay, MAX_RETRY_WAIT_S))
                    continue
                raise ArxivUnavailable(f"HTTP {exc.code}") from exc
            except (OSError, TimeoutError) as exc:  # URLError, socket timeouts, connection resets
                raise ArxivUnavailable(f"{type(exc).__name__}: {exc}") from exc
            finally:
                _last_request = time.monotonic()

    _cache[key] = body
    if len(_cache) > _CACHE_SIZE:
        _cache.popitem(last=False)
    return body


def _keywords(query: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9]+", query.lower())
    return [w for w in words if w not in _STOPWORDS and len(w) > 1][:6]


def _parse(feed_xml: str) -> list[dict]:
    root = ET.fromstring(feed_xml)
    items = []
    for entry in root.findall("a:entry", _ATOM):
        url = (entry.findtext("a:id", "", _ATOM) or "").strip()
        title = " ".join((entry.findtext("a:title", "", _ATOM) or "").split())
        abstract = entry.findtext("a:summary", "", _ATOM) or ""
        if "/api/errors" in url:  # arXiv reports bad queries as a special entry
            raise RuntimeError(f"arXiv API error: {clean_text(abstract, 200)}")
        if not url or not title:
            continue
        authors = [a.findtext("a:name", "", _ATOM) for a in entry.findall("a:author", _ATOM)]
        who = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
        year = (entry.findtext("a:published", "", _ATOM) or "")[:4]
        items.append({
            "title": f"arXiv: {title}",
            "location": url.replace("http://", "https://", 1),
            "content": clean_text(f"{who} ({year}). {abstract}"),
            "type": "paper",
        })
    return items


def _web_fallback(query: str) -> tuple[list[dict], str]:
    """Find arXiv papers through web search limited to arxiv.org. Returns (items, provider)."""
    import os

    from . import web_search as web

    n = config.MAX_RESULTS_PER_TOOL
    results, provider = [], ""
    if os.getenv("TAVILY_API_KEY"):
        try:
            results, provider = web._tavily(query, n, include_domains=["arxiv.org"]), "Tavily"
        except Exception:  # noqa: BLE001 - fall through to DuckDuckGo
            results = []
    if not results:
        results, provider = web._ddg(f"site:arxiv.org {query}", n * 2), "DuckDuckGo"
    items = []
    for r in results:
        host = urlparse(r["location"]).netloc.lower()
        if host == "arxiv.org" or host.endswith(".arxiv.org"):
            title = re.sub(r"^\[[^\]]+\]\s*", "", r["title"])  # drop "[2401.00001]" prefixes
            items.append({**r, "title": f"arXiv: {title}", "type": "paper"})
    return items[:n], provider


def arxiv_search(query: str) -> dict:
    """Search arXiv. Returns {"items": [...], "warnings": [...]}."""
    keywords = _keywords(query)
    if not keywords:
        return {"items": [], "warnings": ["Query had no searchable keywords"]}

    base = {"start": 0, "max_results": config.MAX_RESULTS_PER_TOOL,
            "sortBy": "relevance", "sortOrder": "descending"}

    def search(words: list[str]) -> list[dict]:
        return _parse(_polite_fetch({**base, "search_query": " AND ".join(f"all:{w}" for w in words)}))

    warnings: list[str] = []
    try:
        items = search(keywords)
        if not items and len(keywords) > 3:
            items = search(keywords[:3])
            if items:
                warnings.append(f"No paper matched every keyword; relaxed search to: {' '.join(keywords[:3])}")
    except ArxivUnavailable as exc:
        items, provider = _web_fallback(" ".join(keywords))
        warnings.append(f"arXiv API unavailable ({exc}); found papers via {provider} search on arxiv.org instead")
    return {"items": items, "warnings": warnings}
