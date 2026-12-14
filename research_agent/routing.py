"""Conditional-edge functions: where to go next, decided from the state.

They are pure functions (state in, node name out), so they can be unit-tested
without an LLM. See tests/test_routing.py.
"""
from typing import Literal

from . import config
from .state import AgentState


def route_after_planner(state: AgentState) -> Literal["researcher", "responder"]:
    """Skip research when the planner says the answer is already known
    (e.g. "summarize what you found")."""
    if state.get("needs_research") and state.get("plan"):
        return "researcher"
    return "responder"


def route_after_evaluator(state: AgentState) -> Literal["planner", "responder"]:
    """Answer if the evidence is sufficient or the retry budget is used up;
    otherwise loop back to the planner to try new queries."""
    evaluation = state.get("evaluation") or {}
    if evaluation.get("sufficient"):
        return "responder"
    if state.get("iteration", 0) >= config.MAX_RESEARCH_ROUNDS:
        return "responder"  # stop looping; the responder adds a caveat
    return "planner"
