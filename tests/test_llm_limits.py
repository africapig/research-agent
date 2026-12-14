"""Rate limiter, retry and hard caps around model calls (no network, no real waiting)."""
import pytest
from langchain_core.messages import AIMessage

from research_agent import config, llm
from research_agent.graph import build_graph
from research_agent.state import new_turn_input


class CountingLLM:
    """Fake model: fails with the given errors first, then answers. Counts every call."""

    def __init__(self, errors=(), always_fail=None):
        self.errors = list(errors)
        self.always_fail = always_fail
        self.calls = 0

    def with_structured_output(self, schema, **_):
        return self

    def invoke(self, *_args, **_kwargs):
        self.calls += 1
        if self.always_fail is not None:
            raise self.always_fail
        if self.errors:
            raise self.errors.pop(0)
        return AIMessage(content="ok")


def test_real_model_gets_rate_limiter_and_no_hidden_retries(monkeypatch):
    monkeypatch.setattr(config, "MODEL", "openai:gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-used")
    llm.set_llm(None)
    model = llm.get_llm()  # builds the client only; no request is sent
    assert model.rate_limiter is not None
    assert model.rate_limiter.requests_per_second == pytest.approx(12 / 60)
    assert model.max_retries == 0


def test_temporary_error_is_retried_then_succeeds():
    fake = CountingLLM(errors=[RuntimeError("503 UNAVAILABLE: model overloaded")])
    llm.set_llm(fake)
    assert llm.chat_call("responder", []).content == "ok"
    assert fake.calls == 2 and llm.calls_made() == (2, 2)
    assert any("retrying" in n for n in llm.pop_notes())


def test_permanent_error_is_not_retried():
    fake = CountingLLM(always_fail=RuntimeError("404 NOT_FOUND: model is no longer available"))
    llm.set_llm(fake)
    with pytest.raises(RuntimeError, match="NOT_FOUND"):
        llm.chat_call("responder", [])
    assert fake.calls == 1


def test_retries_stop_after_the_limit():
    fake = CountingLLM(always_fail=RuntimeError("429 RESOURCE_EXHAUSTED"))
    llm.set_llm(fake)
    with pytest.raises(RuntimeError, match="429"):
        llm.chat_call("planner", [])
    assert fake.calls == 1 + config.LLM_MAX_RETRIES


def test_retry_waits_use_server_hint_and_backoff():
    assert llm._retry_delay(RuntimeError("Please retry in 7.5s."), 0) == pytest.approx(8.5)
    assert [llm._retry_delay(RuntimeError("503"), a) for a in range(3)] == [2, 6, 14]
    assert llm._retry_delay(RuntimeError("Please retry in 300s"), 0) == config.LLM_MAX_RETRY_WAIT_S


def test_transient_error_detection():
    assert llm.is_transient(TimeoutError())
    assert llm.is_transient(RuntimeError("429 Too Many Requests"))
    assert llm.is_transient(RuntimeError("503 UNAVAILABLE"))
    assert not llm.is_transient(RuntimeError("404 NOT_FOUND"))
    assert not llm.is_transient(ValueError("API key not valid"))


def test_per_question_cap_blocks_extra_calls(monkeypatch):
    monkeypatch.setattr(config, "LLM_MAX_CALLS_PER_QUESTION", 2)
    fake = CountingLLM()
    llm.set_llm(fake)
    llm.chat_call("a", [])
    llm.chat_call("b", [])
    with pytest.raises(llm.CallBudgetExceeded):
        llm.chat_call("c", [])
    assert fake.calls == 2  # the third call never reached the model
    llm.start_question()
    llm.chat_call("d", [])  # new question: allowed again
    assert fake.calls == 3


def test_per_run_cap_blocks_extra_calls(monkeypatch):
    monkeypatch.setattr(config, "LLM_MAX_CALLS_PER_RUN", 3)
    fake = CountingLLM()
    llm.set_llm(fake)
    for _ in range(3):
        llm.start_question()
        llm.chat_call("x", [])
    llm.start_question()
    with pytest.raises(llm.CallBudgetExceeded, match="run limit"):
        llm.chat_call("x", [])
    assert fake.calls == 3


def test_failing_model_cannot_exceed_question_cap_in_full_graph(monkeypatch):
    """Worst case: the model is down. The graph still answers, within the cap."""
    monkeypatch.setattr(config, "LLM_MAX_CALLS_PER_QUESTION", 4)
    fake = CountingLLM(always_fail=RuntimeError("503 UNAVAILABLE"))
    llm.set_llm(fake)
    graph = build_graph()
    cfg = {"configurable": {"thread_id": "down"}}
    graph.invoke(new_turn_input("How can AI agents help in warehouse management?"), cfg)
    state = graph.get_state(cfg).values

    assert fake.calls == 4  # planner 3 attempts + evaluator 1, then the cap stops the rest
    assert state["final_answer"]  # the agent still answered (backup path)
    assert any("retrying" in e for e in state["errors"])
    assert any("limit of 4 model calls" in e for e in state["errors"])


def test_counter_resets_for_each_question():
    graph = build_graph()  # uses the offline model from conftest
    cfg = {"configurable": {"thread_id": "t"}}
    graph.invoke(new_turn_input("How can AI agents help in warehouse management?"), cfg)
    graph.invoke(new_turn_input("What are the risks of that?"), cfg)
    assert llm.calls_made() == (3, 6)  # 3 per question, 6 in this run
