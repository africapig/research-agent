"""Wikipedia search tool: encyclopedia background (free, no API key).

One call to the MediaWiki API both searches and returns the plain-text
introduction of each matching article (generator=search + prop=extracts),
plus its URL for citation.
"""
from __future__ import annotations

import json
from urllib.parse import quote

from .. import config
from .http import clean_text, http_get

API_URL = "https://en.wikipedia.org/w/api.php"


def _fetch(params: dict) -> str:
    """Network call, kept separate so tests can replace it."""
    return http_get(API_URL, params)


def wikipedia_search(query: str) -> dict:
    """Search English Wikipedia. Returns {"items": [...], "warnings": []}."""
    params = {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": config.MAX_RESULTS_PER_TOOL,
        "prop": "extracts|info",
        "exintro": "1",        # only the introduction section
        "explaintext": "1",    # plain text, no HTML
        "exlimit": "max",
        "inprop": "url",       # include the article URL
        "redirects": "1",
    }
    data = json.loads(_fetch(params))
    if "error" in data:
        raise RuntimeError(f"Wikipedia API error: {data['error'].get('info', data['error'])}")

    pages = sorted(data.get("query", {}).get("pages", []), key=lambda p: p.get("index", 999))
    items = []
    for page in pages:
        extract = page.get("extract", "")
        if not extract.strip():
            continue  # e.g. disambiguation pages with no intro text
        title = page.get("title", "Untitled")
        url = page.get("fullurl") or f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
        items.append({
            "title": f"Wikipedia: {title}",
            "location": url,
            "content": clean_text(extract),
            "type": "wiki",
        })
    return {"items": items, "warnings": []}
