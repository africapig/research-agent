"""arXiv and Wikipedia tools, tested with saved sample responses (no internet)."""
import json

from research_agent.tools import TOOLS, describe_tools, run_tool
from research_agent.tools import arxiv_search as arxiv_module
from research_agent.tools import wikipedia_search as wiki_module

ARXIV_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <published>2024-01-02T00:00:00Z</published>
    <title>Multi-Agent Coordination for
      Warehouse Robots</title>
    <summary>  We study how many robots share
      aisles safely.  </summary>
    <author><name>A. One</name></author>
    <author><name>B. Two</name></author>
    <author><name>C. Three</name></author>
    <author><name>D. Four</name></author>
  </entry>
</feed>"""
EMPTY_FEED = '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'
ERROR_FEED = """<feed xmlns="http://www.w3.org/2005/Atom"><entry>
  <id>http://arxiv.org/api/errors#incorrect_id_format</id><title>Error</title>
  <summary>incorrect id format</summary></entry></feed>"""


def test_all_four_tools_registered():
    assert set(TOOLS) == {"web_search", "doc_retrieval", "arxiv_search", "wikipedia_search"}
    assert "arxiv_search" in describe_tools() and "wikipedia_search" in describe_tools()


def test_arxiv_results_are_parsed(monkeypatch):
    monkeypatch.setattr(arxiv_module, "_fetch", lambda params: ARXIV_FEED)
    result = run_tool("arxiv_search", "multi-agent warehouse robots")
    assert result.ok and len(result.items) == 1
    item = result.items[0]
    assert item["title"] == "arXiv: Multi-Agent Coordination for Warehouse Robots"
    assert item["location"] == "https://arxiv.org/abs/2401.00001v1"
    assert item["content"].startswith("A. One, B. Two, C. Three et al. (2024). We study")
    assert item["type"] == "paper"


def test_arxiv_query_uses_keywords_only(monkeypatch):
    seen = []
    monkeypatch.setattr(arxiv_module, "_fetch", lambda params: seen.append(params) or ARXIV_FEED)
    run_tool("arxiv_search", "find recent papers about warehouse robots")
    assert seen[0]["search_query"] == "all:warehouse AND all:robots"


def test_arxiv_relaxes_query_when_nothing_matches(monkeypatch):
    queries = []

    def fake(params):
        queries.append(params["search_query"])
        return EMPTY_FEED if len(queries) == 1 else ARXIV_FEED

    monkeypatch.setattr(arxiv_module, "_fetch", fake)
    result = run_tool("arxiv_search", "warehouse robots coordination aisles safety")
    assert len(queries) == 2 and queries[1] == "all:warehouse AND all:robots AND all:coordination"
    assert result.ok and result.items
    assert any("relaxed" in w for w in result.warnings)


def test_arxiv_api_error_is_handled(monkeypatch):
    monkeypatch.setattr(arxiv_module, "_fetch", lambda params: ERROR_FEED)
    result = run_tool("arxiv_search", "warehouse robots")
    assert not result.ok and "arXiv API error" in result.error


def test_wikipedia_results_are_parsed_in_rank_order(monkeypatch):
    payload = {"query": {"pages": [
        {"pageid": 2, "title": "Warehouse management system", "index": 2,
         "extract": "A WMS is software...", "fullurl": "https://en.wikipedia.org/wiki/Warehouse_management_system"},
        {"pageid": 1, "title": "Intelligent agent", "index": 1,
         "extract": "In AI, an intelligent agent perceives its environment...",
         "fullurl": "https://en.wikipedia.org/wiki/Intelligent_agent"},
        {"pageid": 3, "title": "Agent (disambiguation)", "index": 3, "extract": ""},
    ]}}
    monkeypatch.setattr(wiki_module, "_fetch", lambda params: json.dumps(payload))
    result = run_tool("wikipedia_search", "intelligent agent warehouse")
    assert result.ok
    assert [i["title"] for i in result.items] == ["Wikipedia: Intelligent agent", "Wikipedia: Warehouse management system"]
    assert result.items[0]["location"] == "https://en.wikipedia.org/wiki/Intelligent_agent"
    assert result.items[0]["type"] == "wiki"


def test_wikipedia_no_results_is_empty_not_error(monkeypatch):
    monkeypatch.setattr(wiki_module, "_fetch", lambda params: json.dumps({"batchcomplete": True}))
    result = run_tool("wikipedia_search", "zzqx qwvb")
    assert result.ok and result.items == []


def test_network_failure_is_contained():
    # conftest makes every real network call fail
    result = run_tool("wikipedia_search", "anything")
    assert not result.ok and "ConnectionError" in result.error


def test_graph_cites_arxiv_paper_end_to_end(monkeypatch):
    """Planner picks arxiv_search -> paper becomes a cited source in the answer."""
    from langchain_core.messages import AIMessage

    from research_agent.graph import build_graph
    from research_agent.llm import set_llm
    from research_agent.schemas import EvaluationResult, Plan, PlannedToolCall
    from research_agent.state import new_turn_input

    class PaperLLM:
        def with_structured_output(self, schema, **_):
            outer = self

            class Runner:
                def invoke(self, _messages):
                    if schema is Plan:
                        return Plan(resolved_query="Papers on warehouse robots", topic="warehouse robots",
                                    needs_research=True,
                                    tool_calls=[PlannedToolCall(tool="arxiv_search", query="warehouse robots")])
                    return EvaluationResult(sufficient=True, reason="ok", missing_info="")
            return Runner()

        def invoke(self, _messages, **_):
            return AIMessage(content="Robots can share aisles safely with coordination [1].")

    set_llm(PaperLLM())
    monkeypatch.setattr(arxiv_module, "_fetch", lambda params: ARXIV_FEED)
    graph = build_graph()
    config = {"configurable": {"thread_id": "papers"}}
    graph.invoke(new_turn_input("Any research papers on warehouse robots?"), config)
    state = graph.get_state(config).values

    assert state["source_registry"][0]["type"] == "paper"
    assert "[1] arXiv: Multi-Agent Coordination for Warehouse Robots — https://arxiv.org/abs/2401.00001v1" in state["final_answer"]


# ---- arXiv politeness and fallback ------------------------------------------------------------

from urllib.error import HTTPError, URLError  # noqa: E402

from research_agent.tools import web_search as web_module  # noqa: E402


def http_429(retry_after="2"):
    return HTTPError(arxiv_module.API_URL, 429, "Too Many Requests", {"Retry-After": retry_after}, None)


def test_arxiv_requests_are_spaced_and_cached(monkeypatch):
    calls, sleeps = [], []
    monkeypatch.setattr(arxiv_module, "_fetch", lambda params: calls.append(params) or ARXIV_FEED)
    monkeypatch.setattr(arxiv_module, "_sleep", sleeps.append)
    run_tool("arxiv_search", "warehouse robots")
    run_tool("arxiv_search", "warehouse robots")       # same search: answered from the cache
    run_tool("arxiv_search", "warehouse drones")
    assert len(calls) == 2
    assert sleeps and all(0 < s <= arxiv_module.MIN_INTERVAL_S for s in sleeps)  # waited between requests


def test_arxiv_429_is_retried_once_after_retry_after(monkeypatch):
    answers = [http_429("2"), ARXIV_FEED]
    sleeps = []

    def fake(params):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(arxiv_module, "_fetch", fake)
    monkeypatch.setattr(arxiv_module, "_sleep", sleeps.append)
    result = run_tool("arxiv_search", "warehouse robots")
    assert result.ok and result.items and not result.warnings
    assert 2 in sleeps  # honoured Retry-After


def test_arxiv_rate_limited_falls_back_to_tavily_on_arxiv_org(monkeypatch):
    def always_429(params):
        raise http_429()

    seen = {}

    def fake_tavily(query, max_results, include_domains=None):
        seen["domains"] = include_domains
        return [{"title": "[2401.00001] Robots in warehouses", "location": "https://arxiv.org/abs/2401.00001",
                 "content": "Abstract text", "type": "web"}]

    monkeypatch.setenv("TAVILY_API_KEY", "fake")
    monkeypatch.setattr(arxiv_module, "_fetch", always_429)
    monkeypatch.setattr(web_module, "_tavily", fake_tavily)
    result = run_tool("arxiv_search", "warehouse robots")
    assert result.ok and seen["domains"] == ["arxiv.org"]
    assert result.items[0]["title"] == "arXiv: Robots in warehouses"
    assert result.items[0]["type"] == "paper"
    assert any("via Tavily search on arxiv.org" in w for w in result.warnings)


def test_arxiv_timeout_falls_back_to_duckduckgo_and_keeps_only_arxiv_links(monkeypatch):
    def timeout(params):
        raise URLError("timed out")

    monkeypatch.setattr(arxiv_module, "_fetch", timeout)
    monkeypatch.setattr(web_module, "_ddg", lambda query, n: [
        {"title": "Paper A", "location": "https://arxiv.org/abs/2501.11111", "content": "x", "type": "web"},
        {"title": "Blog post", "location": "https://example.com/post", "content": "y", "type": "web"},
    ])
    result = run_tool("arxiv_search", "warehouse robots")
    assert result.ok
    assert [i["location"] for i in result.items] == ["https://arxiv.org/abs/2501.11111"]
    assert any("via DuckDuckGo" in w for w in result.warnings)
