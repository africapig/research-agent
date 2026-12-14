"""Small helpers shared by the nodes."""
from __future__ import annotations

from datetime import date

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

from .. import config


def message_text(content) -> str:
    """Model replies can be a string or a list of content blocks; return plain text."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


def format_history(messages: list[AnyMessage], exclude_last: bool = True) -> str:
    """Recent conversation as plain text for prompts (trimmed to HISTORY_WINDOW)."""
    msgs = list(messages or [])
    if exclude_last and msgs and isinstance(msgs[-1], HumanMessage):
        msgs = msgs[:-1]  # the current question is passed separately
    msgs = msgs[-config.HISTORY_WINDOW :]
    lines = []
    for m in msgs:
        role = "User" if isinstance(m, HumanMessage) else "Assistant" if isinstance(m, AIMessage) else "Other"
        lines.append(f"{role}: {message_text(m.content)[:1500]}")
    return "\n".join(lines) or "(no earlier messages)"


def format_evidence(evidence: list[dict]) -> str:
    """One line per evidence item, prefixed by its citation number."""
    if not evidence:
        return "(none)"
    return "\n".join(f"[{e['source_id']}] {e['title']} — {e['content']}" for e in evidence)


def current_question(state: dict) -> str:
    """The best available form of the user's question for this turn."""
    return state.get("resolved_query") or state.get("user_query") or ""


def today() -> str:
    """Today's date for prompts, e.g. 'Sunday, 13 December 2026'."""
    return date.today().strftime("%A, %d %B %Y")
