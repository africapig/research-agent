"""The whole graph, end to end, with the offline LLM and fake web search."""
import re

from research_agent import config
from research_agent.graph import build_graph, make_checkpointer
from research_agent.state import new_turn_input
from research_agent.tools import TOOLS, ToolSpec


def cfg(thread_id):
    return {"configurable": {"thread_id": thread_id}}


def visited_nodes(graph, question, thread_id):
    nodes = []
    for chunk in graph.stream(new_turn_input(question), cfg(thread_id), stream_mode="updates"):
        nodes.extend(chunk.keys())
    return nodes


def test_single_turn_answer_has_valid_citations():
    graph = build_graph()
    nodes = visited_nodes(graph, "How can AI agents help in warehouse management?", "t")
    assert nodes == ["planner", "researcher", "evaluator", "responder"]

    state = graph.get_state(cfg("t")).values
    answer = state["final_answer"]
    assert "Sources:" in answer
    known_ids = {s["id"] for s in state["source_registry"]}
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    assert cited and cited <= known_ids, "every citation must point to a real source"


def test_state_persists_across_turns_and_per_turn_fields_reset():
    graph = build_graph()
    visited_nodes(graph, "How can AI agents help in warehouse management?", "t")
    first = graph.get_state(cfg("t")).values
    visited_nodes(graph, "What are the risks of that?", "t")
    second = graph.get_state(cfg("t")).values

    assert len(second["messages"]) == 4                  # 2 user + 2 assistant
    assert second["topic"] == first["topic"]             # topic remembered
    assert "warehouse" in second["resolved_query"].lower()  # follow-up resolved via memory
    # Source IDs are stable: everything from turn 1 keeps its number.
    assert second["source_registry"][: len(first["source_registry"])] == first["source_registry"]
    assert second["iteration"] == 1                      # per-turn counter was reset


def test_summary_turn_skips_research():
    graph = build_graph()
    visited_nodes(graph, "How can AI agents help in warehouse management?", "t")
    nodes = visited_nodes(graph, "Summarize what you found so far", "t")
    assert nodes == ["planner", "responder"]
    assert "Sources:" in graph.get_state(cfg("t")).values["final_answer"]


def test_retry_loop_stops_at_max_rounds(monkeypatch):
    empty = ToolSpec(fn=lambda q: {"items": []}, description="always empty")
    monkeypatch.setitem(TOOLS, "web_search", empty)
    monkeypatch.setitem(TOOLS, "doc_retrieval", empty)

    graph = build_graph()
    nodes = visited_nodes(graph, "Something nobody has written about", "t")
    state = graph.get_state(cfg("t")).values

    assert nodes.count("researcher") == config.MAX_RESEARCH_ROUNDS
    assert state["iteration"] == config.MAX_RESEARCH_ROUNDS
    assert "couldn't find enough evidence" in state["final_answer"]


def test_web_outage_is_handled_gracefully(monkeypatch):
    monkeypatch.setenv("SIMULATE_SEARCH_FAILURE", "1")
    graph = build_graph()
    visited_nodes(graph, "How can AI agents help in warehouse management?", "t")
    state = graph.get_state(cfg("t")).values

    assert any("web_search" in e and "Simulated" in e for e in state["errors"])
    assert state["final_answer"]                          # still answered
    assert all(s["type"] == "doc" for s in state["source_registry"])  # from local docs only


def test_llm_failure_falls_back_without_crashing(monkeypatch):
    from research_agent.llm import set_llm

    class BrokenLLM:
        def with_structured_output(self, schema, **_):
            return self

        def invoke(self, *_args, **_kwargs):
            raise TimeoutError("model API timed out")

    set_llm(BrokenLLM())
    graph = build_graph()
    visited_nodes(graph, "How can AI agents help in warehouse management?", "t")
    state = graph.get_state(cfg("t")).values
    assert any("planner: model error" in e for e in state["errors"])
    assert "couldn't reach the language model" in state["final_answer"]


def test_threads_are_isolated():
    graph = build_graph()
    visited_nodes(graph, "How can AI agents help in warehouse management?", "a")
    visited_nodes(graph, "Hello", "b")
    assert len(graph.get_state(cfg("a")).values["messages"]) == 2
    assert len(graph.get_state(cfg("b")).values["messages"]) == 2
    assert graph.get_state(cfg("b")).values.get("source_registry", []) == []


def test_sqlite_memory_survives_restart(tmp_path):
    db = str(tmp_path / "chats.sqlite")
    graph = build_graph(make_checkpointer(db))
    visited_nodes(graph, "How can AI agents help in warehouse management?", "t")

    restarted = build_graph(make_checkpointer(db))  # simulates a new program run
    assert len(restarted.get_state(cfg("t")).values["messages"]) == 2
