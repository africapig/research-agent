"""The chat model, plus three safety limits around every model call.

init_chat_model() accepts "provider:model" strings, so switching between
OpenAI, Anthropic, Gemini, ... is a one-line change in .env.
Tests and offline mode swap in a fake model with set_llm().

Nodes never call the model directly; they use structured_call() and
chat_call(), which add:

1. Rate limiting: LangChain's InMemoryRateLimiter spaces calls to stay under
   LLM_REQUESTS_PER_MINUTE (default 12, below Gemini's free limit of 15).
2. Retry: temporary errors (429 rate limit, 503 overloaded, timeouts) are
   retried up to LLM_MAX_RETRIES times with a growing wait. The provider
   library's own hidden retries are turned off (max_retries=0) so every
   attempt is visible and counted.
3. Hard caps: at most LLM_MAX_CALLS_PER_QUESTION attempts per user question
   and LLM_MAX_CALLS_PER_RUN per program run. Past a cap, calls fail fast
   with CallBudgetExceeded, and the nodes fall back to their backup paths.
"""
from __future__ import annotations

import re
import time
import warnings

from . import config

# Some models (e.g. newer Gemini) ignore temperature and warn about it; harmless.
warnings.filterwarnings("ignore", message=".*sampling parameter.*")

_llm = None
_calls_this_question = 0
_calls_this_run = 0
_notes: list[str] = []


class MissingModelError(RuntimeError):
    pass


class CallBudgetExceeded(RuntimeError):
    """Raised instead of calling the model once a hard cap is reached."""


# ---------------------------------------------------------------- the model

def get_llm():
    global _llm
    if _llm is None:
        if not config.MODEL:
            raise MissingModelError(
                "No LLM configured. Set MODEL in .env (e.g. MODEL=openai:gpt-4o-mini) "
                "or run with --offline."
            )
        from langchain.chat_models import init_chat_model
        from langchain_core.rate_limiters import InMemoryRateLimiter

        limiter = InMemoryRateLimiter(
            requests_per_second=config.LLM_REQUESTS_PER_MINUTE / 60,
            check_every_n_seconds=0.1,
            max_bucket_size=config.LLM_BURST,  # allow a short burst (one question's calls)
        )
        _llm = init_chat_model(config.MODEL, temperature=0, rate_limiter=limiter, max_retries=0)
    return _llm


def active_llm():
    """The model currently in use (None until first needed). Used by the web UI."""
    return _llm


def set_llm(llm) -> None:
    """Replace the model (used by --offline mode and by tests). Also resets the counters."""
    global _llm, _calls_this_question, _calls_this_run
    _llm = llm
    _calls_this_question = 0
    _calls_this_run = 0
    _notes.clear()


# ------------------------------------------------------------ call counting

def start_question() -> None:
    """Reset the per-question counter (the planner calls this at the start of each turn)."""
    global _calls_this_question
    _calls_this_question = 0


def calls_made() -> tuple[int, int]:
    """(calls this question, calls this run), for display and tests."""
    return _calls_this_question, _calls_this_run


def pop_notes() -> list[str]:
    """Retry/budget messages since the last call; nodes copy them into state["errors"]."""
    notes = list(_notes)
    _notes.clear()
    return notes


def _spend_one_call(step: str) -> None:
    global _calls_this_question, _calls_this_run
    if _calls_this_run >= config.LLM_MAX_CALLS_PER_RUN:
        raise CallBudgetExceeded(f"{step}: run limit of {config.LLM_MAX_CALLS_PER_RUN} model calls reached")
    if _calls_this_question >= config.LLM_MAX_CALLS_PER_QUESTION:
        raise CallBudgetExceeded(
            f"{step}: limit of {config.LLM_MAX_CALLS_PER_QUESTION} model calls for this question reached"
        )
    _calls_this_question += 1
    _calls_this_run += 1


# ------------------------------------------------------------------- retry

_TRANSIENT_HINTS = re.compile(
    r"\b(429|500|502|503|504)\b|resource[_ ]?exhausted|unavailable|overloaded|rate.?limit|"
    r"too many requests|timed? ?out|temporar",
    re.I,
)


def is_transient(exc: Exception) -> bool:
    """True for errors worth retrying (rate limits, overload, timeouts); False for e.g. 404 or bad keys."""
    if isinstance(exc, CallBudgetExceeded):
        return False
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    for attr in ("status_code", "code", "http_status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value == 429 or value >= 500
    return bool(_TRANSIENT_HINTS.search(f"{type(exc).__name__} {exc}"))


def _retry_delay(exc: Exception, attempt: int) -> float:
    """Use the server's 'retry in Ns' hint if present (capped), else 2s, 6s, 14s..."""
    hint = re.search(r"retry in (\d+(?:\.\d+)?)\s*s", str(exc), re.I)
    if hint:
        return min(float(hint.group(1)) + 1, config.LLM_MAX_RETRY_WAIT_S)
    return min(2 * 2 ** (attempt + 1) - 2, config.LLM_MAX_RETRY_WAIT_S)  # 2s, 6s, 14s, ...


def _sleep(seconds: float) -> None:
    time.sleep(seconds)  # separate function so tests can skip real waiting


def _call_with_retry(step: str, fn):
    attempt = 0
    while True:
        _spend_one_call(step)
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            if attempt >= config.LLM_MAX_RETRIES or not is_transient(exc):
                raise
            wait = _retry_delay(exc, attempt)
            _notes.append(
                f"{step}: temporary model error ({type(exc).__name__}); "
                f"retrying in {wait:.0f}s (retry {attempt + 1}/{config.LLM_MAX_RETRIES})"
            )
            _sleep(wait)
            attempt += 1


# ------------------------------------------------------- what nodes call

def structured_call(step: str, schema, messages):
    """Model call that must return an instance of `schema` (a Pydantic model)."""
    return _call_with_retry(step, lambda: get_llm().with_structured_output(schema).invoke(messages))


def chat_call(step: str, messages):
    """Plain model call returning an AIMessage."""
    return _call_with_retry(step, lambda: get_llm().invoke(messages))
