"""Builds the LangGraph workflow.

    START -> planner --(needs research?)--> researcher -> evaluator --(enough?)--> responder -> END
                  \\-------- no -------------------------------------------------/      ^
                   ^------------------- not enough, retries left ---------------/
"""
from __future__ import annotations

import sqlite3

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from .nodes import evaluator, planner, researcher, responder
from .routing import route_after_evaluator, route_after_planner
from .state import AgentState


def make_checkpointer(sqlite_path: str | None = None):
    """InMemorySaver by default (memory lasts while the program runs).
    With a path, SqliteSaver keeps conversations after a restart too."""
    if not sqlite_path:
        return InMemorySaver()
    from langgraph.checkpoint.sqlite import SqliteSaver

    conn = sqlite3.connect(sqlite_path, check_same_thread=False)
    return SqliteSaver(conn)


def build_graph(checkpointer=None):
    builder = StateGraph(AgentState)

    # Nodes: each is a plain function that takes the state and returns updates.
    builder.add_node("planner", planner)
    builder.add_node("researcher", researcher)
    builder.add_node("evaluator", evaluator)
    builder.add_node("responder", responder)

    # Edges.
    builder.add_edge(START, "planner")
    builder.add_conditional_edges(
        "planner", route_after_planner, {"researcher": "researcher", "responder": "responder"}
    )
    builder.add_edge("researcher", "evaluator")
    builder.add_conditional_edges(
        "evaluator", route_after_evaluator, {"planner": "planner", "responder": "responder"}
    )
    builder.add_edge("responder", END)

    # The checkpointer saves the state after every step, keyed by thread_id.
    return builder.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())
