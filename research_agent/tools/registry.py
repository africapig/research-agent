"""Tool registry: the agent's "function calling" mechanism.

The planner (an LLM) outputs tool calls as data, e.g.
    {"tool": "web_search", "query": "AI agents in warehouses"}
and the researcher looks the name up here and runs the function.
Keeping the mapping in one dict makes adding a tool a one-line change.
"""
from __future__ import annotations

from dataclasses import dataclass

from .. import config
from .base import ToolFn, ToolResult, safe_call
from .arxiv_search import arxiv_search
from .doc_retrieval import doc_retrieval
from .web_search import web_search
from .wikipedia_search import wikipedia_search


@dataclass
class ToolSpec:
    fn: ToolFn
    description: str
    timeout: float | None = None  # seconds; None = config.TOOL_TIMEOUT_S


TOOLS: dict[str, ToolSpec] = {
    "web_search": ToolSpec(
        fn=web_search,
        description="Search the public web. Best for current events, statistics, products, "
        "and anything not in the internal knowledge base.",
    ),
    "doc_retrieval": ToolSpec(
        fn=doc_retrieval,
        description="Keyword search over the internal knowledge base (AI agents, LLM engineering, "
        "RAG, LangGraph, ERP/WMS/MES systems, AI in manufacturing).",
    ),
    "arxiv_search": ToolSpec(
        fn=arxiv_search,
        description="Search arXiv for academic research papers (title, authors, year, abstract). "
        "Best for scientific or technical methods and when the user asks for papers or studies. "
        "Use 2-5 specific keywords. Prefer ONE arxiv_search call per round (arXiv rate-limits requests).",
        timeout=60,  # includes arXiv's 3-second spacing, one retry and the arxiv.org web fallback
    ),
    "wikipedia_search": ToolSpec(
        fn=wikipedia_search,
        description="Look up Wikipedia article summaries. Best for definitions, background and "
        "well-established facts about concepts, technologies, organisations or people.",
    ),
}


def describe_tools() -> str:
    """Tool list in the text form used inside the planner prompt."""
    return "\n".join(f"- {name}: {spec.description}" for name, spec in TOOLS.items())


def run_tool(name: str, query: str) -> ToolResult:
    """Run a tool by name. Unknown names are reported, never raised."""
    spec = TOOLS.get(name)
    if spec is None:
        # Error case: the LLM asked for a tool that doesn't exist.
        return ToolResult(name, query, ok=False, error=f"Unknown tool '{name}'. Available: {', '.join(TOOLS)}")
    return safe_call(spec.fn, query, tool_name=name, timeout=spec.timeout or config.TOOL_TIMEOUT_S)
