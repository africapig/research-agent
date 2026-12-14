"""Responder node: writes the final answer with citations.

Reads:  messages, resolved_query, evidence, source_registry, evaluation, errors
Writes: final_answer, messages (appends the AI reply)

The "Sources" list is built by code, not by the model: it contains exactly the
sources whose numbers the answer cites, so every citation is real.
"""
from __future__ import annotations

import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from .. import llm
from ..prompts import RESPONDER_SYSTEM, RESPONDER_USER
from ..state import AgentState
from .common import current_question, format_evidence, format_history, message_text, today

CAVEAT = (
    "⚠️ I couldn't find enough evidence for every part of this question after "
    "{rounds} research round(s), so parts of this answer may be incomplete."
)


def _format_known_sources(registry: list[dict]) -> str:
    if not registry:
        return "(none yet)"
    return "\n".join(f"[{s['id']}] {s['title']} ({s['location']})" for s in registry)


def _sources_block(body: str, evidence: list[dict], registry: list[dict]) -> str:
    """List the sources actually cited in the answer (or, if the model cited
    nothing, the sources of this turn's evidence)."""
    by_id = {s["id"]: s for s in registry}
    cited = [int(n) for n in dict.fromkeys(re.findall(r"\[(\d+)\]", body)) if int(n) in by_id]
    if not cited:
        cited = list(dict.fromkeys(e["source_id"] for e in evidence))
    if not cited:
        return ""
    lines = [f"[{i}] {by_id[i]['title']} — {by_id[i]['location']}" for i in sorted(cited)]
    return "\n\nSources:\n" + "\n".join(lines)


def _fallback_answer(question: str, evidence: list[dict], exc: Exception) -> str:
    """Used when the LLM call fails: still give the user what was found."""
    header = f"I couldn't reach the language model ({type(exc).__name__}), so here are the raw findings for: {question}"
    if not evidence:
        return header + "\n\nNo evidence was found either. Please try again later."
    bullets = "\n".join(f"- {e['content'][:200]}… [{e['source_id']}]" for e in evidence[:6])
    return f"{header}\n\n{bullets}"


def responder(state: AgentState) -> dict:
    question = current_question(state)
    evidence = state.get("evidence", [])
    registry = state.get("source_registry", [])
    evaluation = state.get("evaluation") or {}
    errors = state.get("errors", [])
    rounds = state.get("iteration", 0)

    # Research ran but the evaluator never said "sufficient" -> retries ran out.
    out_of_retries = bool(state.get("needs_research")) and rounds > 0 and not evaluation.get("sufficient", False)

    notes = []
    if errors:
        notes.append("Problems during research: " + "; ".join(errors[-5:]))
    if out_of_retries:
        notes.append("Evidence is limited even after the maximum number of research rounds. Be explicit about uncertainty.")
    if not state.get("needs_research"):
        notes.append("No new research this turn: answer from the conversation and known sources.")

    prompt = [
        SystemMessage(content=RESPONDER_SYSTEM.format(today=today())),
        HumanMessage(
            content=RESPONDER_USER.format(
                history=format_history(state.get("messages", [])),
                question=question,
                evidence=format_evidence(evidence),
                sources=_format_known_sources(registry),
                notes="\n".join(notes) or "(none)",
            )
        ),
    ]

    try:
        body = message_text(llm.chat_call("responder", prompt).content).strip()
        if not body:
            raise ValueError("empty answer from model")
    except Exception as exc:  # noqa: BLE001
        # Error case: the LLM itself failed. Degrade to an extractive answer.
        body = _fallback_answer(question, evidence, exc)

    if out_of_retries:
        body = CAVEAT.format(rounds=rounds) + "\n\n" + body

    final = body + _sources_block(body, evidence, registry)
    new_errors = llm.pop_notes()
    update = {"final_answer": final, "messages": [AIMessage(content=final)]}
    if new_errors:
        update["errors"] = list(errors) + new_errors
    return update
