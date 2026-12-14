"""Evaluator node: decides whether the evidence is good enough.

Reads:  resolved_query, evidence
Writes: evaluation (and errors if the model fails)

Two layers:
1. A rule check: no evidence at all -> insufficient (no LLM call needed).
2. An LLM judgment for everything else, with a rule-based fallback if the
   model call fails.
The routing decision itself lives in routing.py.
"""
from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from .. import llm
from ..prompts import EVALUATOR_SYSTEM, EVALUATOR_USER
from ..schemas import EvaluationResult
from ..state import AgentState
from .common import current_question, format_evidence


def evaluator(state: AgentState) -> dict:
    evidence = state.get("evidence", [])

    if not evidence:
        return {
            "evaluation": {
                "sufficient": False,
                "reason": "No tool returned any evidence.",
                "missing_info": "Any relevant information; try broader or rephrased queries.",
            }
        }

    prompt = [
        SystemMessage(content=EVALUATOR_SYSTEM),
        HumanMessage(content=EVALUATOR_USER.format(question=current_question(state), evidence=format_evidence(evidence))),
    ]
    errors = list(state.get("errors", []))
    try:
        result = llm.structured_call("evaluator", EvaluationResult, prompt)
        if result is None:
            raise ValueError("model returned no evaluation")
        evaluation = {
            "sufficient": bool(result.sufficient),
            "reason": result.reason,
            "missing_info": result.missing_info,
        }
    except Exception as exc:  # noqa: BLE001
        # Fallback: treat 2+ snippets as enough rather than looping on a broken model.
        sufficient = len(evidence) >= 2
        errors.extend(llm.pop_notes())
        errors.append(f"evaluator: model error ({type(exc).__name__}: {exc}); used rule-based check")
        evaluation = {
            "sufficient": sufficient,
            "reason": f"Rule-based check: {len(evidence)} evidence item(s) found.",
            "missing_info": "" if sufficient else "More relevant sources.",
        }
    errors.extend(llm.pop_notes())  # e.g. "retrying in 2s" after a 503
    return {"evaluation": evaluation, "errors": errors}
