"""Shared tool plumbing: the ToolResult type and the safe_call() wrapper.

Every tool goes through safe_call(), so a failing tool (timeout, network
error, bad input, empty results) becomes a ToolResult with ok=False instead
of an exception that would crash the graph.
"""
from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass, field
from typing import Callable

# A small shared pool so a hung tool call can be abandoned after a timeout.
# (Python cannot kill a thread; the call keeps running in the background but
# the agent stops waiting for it.)
_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="tool")


@dataclass
class ToolResult:
    """Uniform result returned by every tool call."""
    tool: str
    query: str
    ok: bool
    # Each item: {"title": str, "location": str, "content": str, "type": "web" | "doc"}
    items: list[dict] = field(default_factory=list)
    error: str | None = None
    # Non-fatal problems, e.g. "Tavily failed, used DuckDuckGo instead".
    warnings: list[str] = field(default_factory=list)


def _short(message: str, limit: int = 220) -> str:
    """Keep error text readable: first line only, capped in length."""
    first_line = " ".join(str(message).split("\r\n")[0].split())
    return first_line if len(first_line) <= limit else first_line[: limit - 1] + "…"


# A tool function takes a query and returns {"items": [...], "warnings": [...]}.
ToolFn = Callable[[str], dict]


def safe_call(fn: ToolFn, query: str, *, tool_name: str, timeout: float) -> ToolResult:
    """Run a tool with input validation, a timeout and error capture."""
    # Error case: invalid tool input.
    if not isinstance(query, str) or not query.strip():
        return ToolResult(tool_name, str(query), ok=False, error="Invalid input: empty search query")
    query = query.strip()[:300]  # keep queries a sane length

    future = _EXECUTOR.submit(fn, query)
    try:
        output = future.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        # Error case: API timeout.
        return ToolResult(tool_name, query, ok=False, error=f"Timed out after {timeout:.0f}s")
    except Exception as exc:  # noqa: BLE001 - any tool failure must be contained
        return ToolResult(tool_name, query, ok=False, error=_short(f"{type(exc).__name__}: {exc}"))

    items = list(output.get("items", []))
    warnings = [_short(w) for w in output.get("warnings", [])]
    return ToolResult(tool_name, query, ok=True, items=items, warnings=warnings)
