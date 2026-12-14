"""Researcher node: runs the planned tool calls and records the evidence.

Reads:  plan, evidence, source_registry, errors, iteration
Writes: evidence, source_registry, errors, iteration (+1)

No LLM call here: tool execution is plain, deterministic code.
"""
from __future__ import annotations

from ..state import AgentState, Evidence, Source
from ..tools import run_tool


def _register_source(registry: list[Source], item: dict) -> int:
    """Return the source's stable ID, adding it to the registry if it's new."""
    for src in registry:
        if src["location"] == item["location"] and src["title"] == item["title"]:
            return src["id"]
    new_id = len(registry) + 1
    registry.append({"id": new_id, "title": item["title"], "location": item["location"], "type": item["type"]})
    return new_id


def researcher(state: AgentState) -> dict:
    # Copy lists: nodes must return new values, not mutate the saved state.
    registry: list[Source] = [dict(s) for s in state.get("source_registry", [])]
    evidence: list[Evidence] = list(state.get("evidence", []))
    errors: list[str] = list(state.get("errors", []))
    seen = {(e["source_id"], e["content"]) for e in evidence}

    for call in state.get("plan", []):
        result = run_tool(call.get("tool", ""), call.get("query", ""))
        errors.extend(f"{result.tool}: {w}" for w in result.warnings)

        if not result.ok:
            errors.append(f"{result.tool}('{result.query}') failed: {result.error}")
            continue
        if not result.items:
            # Error case: empty results. The evaluator will see thin evidence and may retry.
            errors.append(f"{result.tool}('{result.query}') returned no results")
            continue

        for item in result.items:
            source_id = _register_source(registry, item)
            if (source_id, item["content"]) in seen:
                continue  # same snippet found by an earlier query
            seen.add((source_id, item["content"]))
            evidence.append(
                {
                    "source_id": source_id,
                    "tool": result.tool,
                    "query": result.query,
                    "title": item["title"],
                    "content": item["content"],
                }
            )

    return {
        "evidence": evidence,
        "source_registry": registry,
        "errors": errors,
        "iteration": state.get("iteration", 0) + 1,
    }
