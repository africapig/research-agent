"""Tools on their own, including every error case."""
import time

from research_agent.tools import run_tool, safe_call
from research_agent.tools import web_search as web_module


def test_doc_retrieval_finds_relevant_section():
    result = run_tool("doc_retrieval", "warehouse management picking")
    assert result.ok
    assert result.items, "expected at least one match"
    assert any("Warehouse" in item["title"] for item in result.items)
    assert all(item["location"].endswith(".md") for item in result.items)


def test_doc_retrieval_no_match_returns_empty_not_error():
    result = run_tool("doc_retrieval", "zzqx qwvb")
    assert result.ok and result.items == []


def test_empty_query_is_rejected_gracefully():
    result = run_tool("web_search", "   ")
    assert not result.ok and "empty" in result.error.lower()


def test_unknown_tool_is_reported_not_raised():
    result = run_tool("teleport", "anything")
    assert not result.ok and "Unknown tool" in result.error


def test_timeout_is_handled():
    def slow(query):
        time.sleep(2)
        return {"items": []}

    result = safe_call(slow, "q", tool_name="slow", timeout=0.2)
    assert not result.ok and "Timed out" in result.error


def test_exception_inside_tool_is_contained():
    def broken(query):
        raise ConnectionError("network down")

    result = safe_call(broken, "q", tool_name="broken", timeout=5)
    assert not result.ok and "ConnectionError" in result.error


def test_tavily_failure_falls_back_to_duckduckgo(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "fake-key")

    def failing_tavily(query, max_results):
        raise RuntimeError("401 unauthorized")

    monkeypatch.setattr(web_module, "_tavily", failing_tavily)
    result = run_tool("web_search", "AI agents")
    assert result.ok and result.items
    assert any("used DuckDuckGo" in w for w in result.warnings)


def test_web_urls_are_cleaned():
    assert web_module._real_url("/go/v1/abc") is None                      # relative: dropped
    assert web_module._real_url("") is None
    assert web_module._real_url("//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa") == "https://example.com/a"
    assert web_module._real_url("https://example.org/b") == "https://example.org/b"


def test_simulated_outage_returns_error(monkeypatch):
    monkeypatch.setenv("SIMULATE_SEARCH_FAILURE", "1")
    result = run_tool("web_search", "AI agents")
    assert not result.ok and "Simulated" in result.error
