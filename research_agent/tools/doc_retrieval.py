"""Local document retrieval: BM25 keyword search over data/knowledge_base/*.md.

Each Markdown file is split into sections (at "## " headings) so a result
points to a specific part of a document, not the whole file.

Why BM25 and not embeddings? No extra API key, no vector database, instant
start-up, and results are easy to explain. For a small knowledge base the
quality is good enough; see docs/writeup.md for the trade-off.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

from .. import config

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "what",
    "when", "which", "who", "why", "with", "you", "your", "about", "into", "their",
}


def _tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in _STOPWORDS and len(w) > 1]


def _split_sections(path: Path) -> list[dict]:
    """Split one Markdown file into sections, keeping the heading as a title."""
    text = path.read_text(encoding="utf-8")
    doc_title = path.stem.replace("_", " ").title()
    first_line = text.strip().splitlines()[0] if text.strip() else ""
    if first_line.startswith("# "):
        doc_title = first_line[2:].strip()

    sections, heading, buf = [], doc_title, []
    for line in text.splitlines():
        if line.startswith("## "):
            if "".join(buf).strip():
                sections.append((heading, "\n".join(buf)))
            heading, buf = f"{doc_title} – {line[3:].strip()}", []
        elif not line.startswith("# "):
            buf.append(line)
    if "".join(buf).strip():
        sections.append((heading, "\n".join(buf)))

    rel = path.relative_to(config.PROJECT_ROOT) if path.is_relative_to(config.PROJECT_ROOT) else path
    return [
        {"title": title, "location": str(rel).replace("\\", "/"), "content": " ".join(body.split()), "type": "doc"}
        for title, body in sections
    ]


@lru_cache(maxsize=4)
def _load_index(kb_dir: str) -> tuple[BM25Okapi, list[dict]]:
    """Build (and cache) the BM25 index for a knowledge-base folder."""
    folder = Path(kb_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"Knowledge base folder not found: {folder}")
    chunks = [c for f in sorted(folder.glob("*.md")) for c in _split_sections(f)]
    if not chunks:
        raise FileNotFoundError(f"No .md documents in knowledge base folder: {folder}")
    corpus = [_tokenize(c["title"] + " " + c["content"]) for c in chunks]
    return BM25Okapi(corpus), chunks


def doc_retrieval(query: str) -> dict:
    """Search the local knowledge base. Returns {"items": [...], "warnings": []}."""
    bm25, chunks = _load_index(str(config.KB_DIR))
    tokens = _tokenize(query)
    if not tokens:
        return {"items": [], "warnings": ["Query had no searchable words"]}

    scores = bm25.get_scores(tokens)
    ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    top = scores[ranked[0]] if ranked else 0
    items = []
    for i in ranked[: config.MAX_RESULTS_PER_TOOL]:
        # Stop at sections with no keyword overlap, or far weaker than the best match.
        if scores[i] <= 0 or scores[i] < 0.35 * top:
            break
        item = dict(chunks[i])
        item["content"] = item["content"][: config.EVIDENCE_CHARS]
        items.append(item)
    return {"items": items, "warnings": []}
