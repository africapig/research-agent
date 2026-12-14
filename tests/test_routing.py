"""Conditional edges, tested as plain functions."""
from research_agent import config
from research_agent.routing import route_after_evaluator, route_after_planner


def test_planner_routes_to_researcher_when_research_needed():
    state = {"needs_research": True, "plan": [{"tool": "web_search", "query": "x"}]}
    assert route_after_planner(state) == "researcher"


def test_planner_skips_research_when_not_needed():
    assert route_after_planner({"needs_research": False, "plan": []}) == "responder"


def test_evaluator_sufficient_goes_to_responder():
    assert route_after_evaluator({"evaluation": {"sufficient": True}, "iteration": 1}) == "responder"


def test_evaluator_insufficient_retries_when_budget_left():
    assert route_after_evaluator({"evaluation": {"sufficient": False}, "iteration": 1}) == "planner"


def test_evaluator_stops_at_max_rounds():
    state = {"evaluation": {"sufficient": False}, "iteration": config.MAX_RESEARCH_ROUNDS}
    assert route_after_evaluator(state) == "responder"
