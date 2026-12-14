"""Shared test fixtures. Tests never call a real LLM or the internet."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from research_agent import llm as llm_module  # noqa: E402
from research_agent.llm import set_llm  # noqa: E402
from research_agent.offline_llm import OfflineLLM  # noqa: E402
from research_agent.tools import arxiv_search as arxiv_module  # noqa: E402
from research_agent.tools import web_search as web_module  # noqa: E402
from research_agent.tools import wikipedia_search as wiki_module  # noqa: E402

FAKE_WEB_RESULTS = [
    {"title": "AI in warehouses (example)", "location": "https://example.com/ai-warehouse",
     "content": "AI agents can automate inventory questions and replenishment suggestions.", "type": "web"},
    {"title": "Risks of AI agents (example)", "location": "https://example.com/ai-risks",
     "content": "Agents can hallucinate, so high-impact actions need human approval.", "type": "web"},
]


@pytest.fixture(autouse=True)
def offline_everything(monkeypatch):
    """Use the offline LLM and a fake web search in every test."""
    set_llm(OfflineLLM())
    monkeypatch.setattr(llm_module, "_sleep", lambda seconds: None)  # no real waiting
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    # No real model in tests, even if .env sets MODEL (the web UI then defaults to offline mode).
    from research_agent import config
    monkeypatch.setattr(config, "MODEL", "")
    monkeypatch.setenv("SIMULATE_SEARCH_FAILURE", "0")
    monkeypatch.setattr(web_module, "_ddg", lambda query, max_results: list(FAKE_WEB_RESULTS))

    def no_network(params):
        raise ConnectionError("network disabled in tests")

    monkeypatch.setattr(arxiv_module, "_fetch", no_network)
    monkeypatch.setattr(arxiv_module, "_sleep", lambda seconds: None)  # no real 3-second waits
    arxiv_module._cache.clear()                                           # no results leaking between tests
    monkeypatch.setattr(wiki_module, "_fetch", no_network)
    yield
    set_llm(None)
