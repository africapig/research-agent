"""Runs one user turn through the graph and (optionally) prints each step.

Shared by main.py (interactive chat) and scripts/demo.py (scripted demo).
"""
from __future__ import annotations

from typing import Callable

from .state import new_turn_input

import os

if os.name == "nt":
    os.system("")  # enables ANSI colours in the classic Windows console

DIM, BOLD, RED, RESET = "\033[2m", "\033[1m", "\033[31m", "\033[0m"


def _describe(node: str, update: dict) -> list[str]:
    """Human-readable summary of what a node just changed."""
    if node == "planner":
        lines = [f"{BOLD}→ planner{RESET}  standalone question: {update.get('resolved_query')!r}"]
        if update.get("needs_research"):
            calls = ", ".join(f"{c['tool']}({c['query']!r})" for c in update.get("plan", []))
            lines.append(f"   research needed: yes → plan: {calls}")
        else:
            lines.append("   research needed: no → going straight to responder")
        return lines
    if node == "researcher":
        return [
            f"{BOLD}→ researcher{RESET}  round {update.get('iteration')}: "
            f"{len(update.get('evidence', []))} evidence item(s), "
            f"{len(update.get('source_registry', []))} source(s) known in this conversation"
        ]
    if node == "evaluator":
        ev = update.get("evaluation", {})
        verdict = "sufficient" if ev.get("sufficient") else "NOT sufficient"
        return [f"{BOLD}→ evaluator{RESET}  {verdict}: {ev.get('reason', '')}"]
    if node == "responder":
        return [f"{BOLD}→ responder{RESET}  answer written ({len(update.get('final_answer', ''))} chars)"]
    return [f"→ {node}"]


def run_turn(graph, question: str, thread_id: str, verbose: bool = False, printer: Callable = print) -> str:
    """Send one message to the agent and return its final answer."""
    config = {"configurable": {"thread_id": thread_id}}
    shown_errors: set[str] = set()
    try:
        # stream_mode="updates" yields {node_name: update} after each node runs.
        for chunk in graph.stream(new_turn_input(question), config, stream_mode="updates"):
            if not verbose:
                continue
            for node, update in chunk.items():
                for line in _describe(node, update or {}):
                    printer(f"{DIM}{line}{RESET}" if not line.startswith(BOLD) else line)
                for err in (update or {}).get("errors", []):
                    if err not in shown_errors:
                        shown_errors.add(err)
                        printer(f"   {RED}! handled error:{RESET} {err}")
    except Exception as exc:  # noqa: BLE001 - last line of defence: never crash the chat
        return f"Sorry, something went wrong while researching ({type(exc).__name__}: {exc}). Please try again."

    return graph.get_state(config).values.get("final_answer") or "(no answer produced)"
