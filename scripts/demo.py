"""Scripted demo for the video. Covers every demo requirement:

  1. Multi-step query with tool calls        (turn 1)
  2. State maintained across turns           (turns 2, 3 and 4)
  3. Planner choosing a different tool       (turn 3, arXiv papers)
  4. Conditional edge that skips research    (turn 4)
  5. Graceful error handling                 (turn 5, simulated web outage)
  6. Separate threads have separate memory   (turn 6, new thread_id)

Usage:
    python scripts/demo.py            # uses MODEL from .env (6 steps)
    python scripts/demo.py --offline  # no API key needed
    python scripts/demo.py --pause    # wait for Enter between steps (nice for recording)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow running from anywhere

from research_agent.graph import build_graph  # noqa: E402
from research_agent.llm import set_llm  # noqa: E402
from research_agent.offline_llm import OfflineLLM  # noqa: E402
from research_agent.runner import run_turn  # noqa: E402

STEPS = [
    ("1. Multi-step research query (planner → tools → evaluator → responder)",
     "demo", "How can AI agents help in warehouse management systems?", False),
    ("2. Follow-up: the agent must remember what 'that' refers to",
     "demo", "What are the main risks of doing that?", False),
    ("3. Follow-up asking for papers: the planner picks the arXiv tool",
     "demo", "Are there any research papers on that?", False),
    ("4. No new research needed: conditional edge goes straight to the responder",
     "demo", "Summarize everything you've found so far, with sources.", False),
    ("5. Error handling: web search is down (simulated), the agent still answers",
     "demo", "Which KPIs should a manufacturer track for this?", True),
    ("6. New thread_id = new, empty memory",
     "demo-2", "What did we talk about before?", False),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--pause", action="store_true")
    args = parser.parse_args()

    if args.offline:
        set_llm(OfflineLLM())
    graph = build_graph()

    for title, thread_id, question, simulate_failure in STEPS:
        if args.pause:
            input("\n[press Enter for the next step]")
        print("\n" + "=" * 78 + f"\n{title}\n(thread_id = {thread_id})\n" + "=" * 78)
        print(f"You: {question}\n")

        os.environ["SIMULATE_SEARCH_FAILURE"] = "1" if simulate_failure else "0"
        answer = run_turn(graph, question, thread_id, verbose=True)
        os.environ["SIMULATE_SEARCH_FAILURE"] = "0"

        print(f"\nAssistant:\n{answer}")

    state = graph.get_state({"configurable": {"thread_id": "demo"}}).values
    print("\n" + "=" * 78)
    print(f"Saved state for thread 'demo': {len(state['messages'])} messages, "
          f"{len(state['source_registry'])} sources, topic = {state.get('topic')!r}")


if __name__ == "__main__":
    main()
