"""Planner node: understands the question and decides what to look up.

Reads:  messages, topic, user_query, (on retries) plan + evaluation
Writes: resolved_query, topic, needs_research, plan, errors
"""
from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from .. import config
from .. import llm
from ..prompts import PLANNER_SYSTEM, PLANNER_USER, RETRY_NOTE
from ..schemas import Plan, PlannedToolCall
from ..state import AgentState
from ..tools import describe_tools
from .common import format_history, today


def default_tool_calls(query: str) -> list[dict]:
    """Safe fallback plan: search both sources with the question itself."""
    return [{"tool": "web_search", "query": query}, {"tool": "doc_retrieval", "query": query}]


def planner(state: AgentState) -> dict:
    question = state.get("user_query", "")
    topic = state.get("topic", "")
    iteration = state.get("iteration", 0)
    errors = list(state.get("errors", []))
    if iteration == 0:
        llm.start_question()  # new user question: reset the per-question call cap

    # On a retry, tell the model what was tried and what the evaluator found missing.
    retry_note = ""
    if iteration > 0:
        evaluation = state.get("evaluation") or {}
        tried = ", ".join(f"{c['tool']}('{c['query']}')" for c in state.get("plan", [])) or "none"
        retry_note = RETRY_NOTE.format(
            round_no=iteration + 1,
            previous_queries=tried,
            missing_info=evaluation.get("missing_info") or evaluation.get("reason", ""),
        )

    prompt = [
        SystemMessage(content=PLANNER_SYSTEM.format(tools=describe_tools(), today=today())),
        HumanMessage(
            content=PLANNER_USER.format(
                history=format_history(state.get("messages", [])),
                topic=topic or "(not set yet)",
                question=question,
                retry_note=retry_note,
            )
        ),
    ]

    try:
        plan = llm.structured_call("planner", Plan, prompt)
        if plan is None:
            raise ValueError("model returned no plan")
    except Exception as exc:  # noqa: BLE001
        # Error case: the model failed or returned output that didn't match the schema.
        errors.extend(llm.pop_notes())
        errors.append(f"planner: model error ({type(exc).__name__}: {exc}); used a default plan")
        plan = Plan(
            resolved_query=question,
            topic=topic or question[:60],
            needs_research=True,
            tool_calls=[PlannedToolCall(**c) for c in default_tool_calls(question)],
        )

    errors = errors + llm.pop_notes()  # e.g. "retrying in 2s" after a 503
    resolved = (plan.resolved_query or question).strip()
    tool_calls = [
        {"tool": c.tool.strip(), "query": c.query.strip()} for c in plan.tool_calls
    ][: config.MAX_TOOL_CALLS_PER_ROUND]

    # A retry exists to search again, so research is forced on retries.
    needs_research = bool(plan.needs_research) or iteration > 0
    if needs_research and not tool_calls:
        tool_calls = default_tool_calls(resolved)

    return {
        "resolved_query": resolved,
        "topic": (plan.topic or topic or resolved[:60]).strip(),
        "needs_research": needs_research,
        "plan": tool_calls if needs_research else [],
        "errors": errors,
    }
