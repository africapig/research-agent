"""A tiny rule-based stand-in for a real LLM.

Used by `--offline` mode and by the tests, so the whole graph can run with no
API key and no cost. It is NOT smart: it plans "search both tools", accepts
any non-empty evidence, and writes an extractive answer. It exists to test the
plumbing (routing, state, persistence, error handling), not answer quality.

It mimics the two LangChain methods the nodes use:
    llm.invoke(messages)                        -> AIMessage
    llm.with_structured_output(Model).invoke()  -> Model instance
"""
from __future__ import annotations

import re

from langchain_core.messages import AIMessage

from .schemas import EvaluationResult, Plan, PlannedToolCall

_NO_RESEARCH = re.compile(r"^\s*(summari[sz]e|recap|list (the |all )?sources|what have you found|thanks|thank you|hi|hello)\b", re.I)
_FOLLOW_UP = re.compile(r"\b(it|that|this|they|them|those|these)\b", re.I)


def _tag(text: str, name: str) -> str:
    """Content of the LAST <name>...</name> block (system prompts mention tag
    names too, so the real data block is the last one)."""
    start = text.rfind(f"<{name}>")
    if start == -1:
        return ""
    start += len(name) + 2
    end = text.find(f"</{name}>", start)
    return text[start : end if end != -1 else len(text)].strip()


def _prompt_text(messages) -> str:
    return "\n".join(str(getattr(m, "content", m)) for m in messages)


class _Structured:
    def __init__(self, schema):
        self.schema = schema

    def invoke(self, messages):
        text = _prompt_text(messages)
        if self.schema is Plan:
            return self._plan(text)
        if self.schema is EvaluationResult:
            has_evidence = bool(re.search(r"^\[\d+\]", _tag(text, "evidence"), re.M))
            return EvaluationResult(
                sufficient=has_evidence,
                reason="Offline check: evidence found." if has_evidence else "Offline check: no evidence.",
                missing_info="" if has_evidence else "relevant sources",
            )
        raise ValueError(f"OfflineLLM has no rule for schema {self.schema.__name__}")

    @staticmethod
    def _plan(text: str) -> Plan:
        question = _tag(text, "question")
        topic = _tag(text, "current_topic")
        topic = "" if topic.startswith("(") else topic
        is_retry = "<retry>" in text

        if _NO_RESEARCH.search(question) and not is_retry:
            return Plan(resolved_query=question, topic=topic or question[:60], needs_research=False, tool_calls=[])

        # Crude follow-up resolution: attach the topic when the question uses "it/that".
        resolved = f"{question} (about {topic})" if topic and _FOLLOW_UP.search(question) else question
        query = f"{topic} {question}" if topic and _FOLLOW_UP.search(question) else question
        if is_retry:  # broaden: keep only the longer words
            query = " ".join(w for w in re.findall(r"[A-Za-z]+", query) if len(w) > 4) or query
        calls = [PlannedToolCall(tool="web_search", query=query), PlannedToolCall(tool="doc_retrieval", query=query)]
        if re.search(r"\b(papers?|stud(y|ies)|academic|arxiv)\b", question, re.I):
            calls.append(PlannedToolCall(tool="arxiv_search", query=query))
        if re.match(r"\s*(what|who) (is|are|was)\b|\s*define\b", question, re.I):
            calls.append(PlannedToolCall(tool="wikipedia_search", query=query))
        return Plan(resolved_query=resolved, topic=topic or question[:60], needs_research=True, tool_calls=calls)


class OfflineLLM:
    def with_structured_output(self, schema, **_kwargs):
        return _Structured(schema)

    def invoke(self, messages, **_kwargs) -> AIMessage:
        text = _prompt_text(messages)
        question = _tag(text, "question")
        evidence_lines = re.findall(r"^\[(\d+)\] (.+?) — (.+)$", _tag(text, "evidence"), re.M)
        source_lines = re.findall(r"^\[(\d+)\] (.+)$", _tag(text, "known_sources"), re.M)

        if evidence_lines:
            bullets = []
            for sid, title, content in evidence_lines[:5]:
                first_sentence = re.split(r"(?<=[.!?])\s", content.strip())[0]
                bullets.append(f"- {first_sentence[:220]} [{sid}]")
            body = f"(Offline mode: extractive answer, no LLM.) Findings for \"{question}\":\n" + "\n".join(bullets)
        elif source_lines:
            listed = "\n".join(f"- {title} [{sid}]" for sid, title in source_lines[:8])
            body = f"(Offline mode.) Summary of what we've covered so far, by source:\n{listed}"
        else:
            body = f"(Offline mode.) I couldn't find any information for \"{question}\"."
        return AIMessage(content=body)
