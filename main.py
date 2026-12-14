"""Interactive chat with the research assistant.

Usage:
    python main.py                      # chat using the model in .env
    python main.py --verbose            # also show each node, tool call and decision
    python main.py --offline            # no API key needed (rule-based stand-in model)
    python main.py --persist chats.sqlite --thread-id work   # memory survives restarts

Commands inside the chat:
    /new            start a new conversation (new thread_id, empty memory)
    /thread NAME    switch to (or resume) conversation NAME
    /state          show what the agent remembers in this conversation
    /exit           quit
"""
from __future__ import annotations

import argparse
import logging
import sys
import uuid

from research_agent import config
from research_agent.graph import build_graph, make_checkpointer
from research_agent.llm import MissingModelError, get_llm, set_llm
from research_agent.offline_llm import OfflineLLM
from research_agent.runner import run_turn


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Research Assistant Agent (LangGraph)")
    p.add_argument("--thread-id", default="default", help="conversation ID; same ID = same memory")
    p.add_argument("--verbose", "-v", action="store_true", help="print each step of the graph")
    p.add_argument("--offline", action="store_true", help="use the rule-based offline model (no API key)")
    p.add_argument("--persist", metavar="SQLITE_FILE", help="save conversations to a SQLite file")
    return p.parse_args()


def print_state(graph, thread_id: str) -> None:
    values = graph.get_state({"configurable": {"thread_id": thread_id}}).values
    if not values:
        print(f"(thread '{thread_id}' has no saved state yet)")
        return
    print(f"thread_id : {thread_id}")
    print(f"topic     : {values.get('topic') or '-'}")
    print(f"messages  : {len(values.get('messages', []))} saved")
    print("sources   :")
    for s in values.get("source_registry", []):
        print(f"   [{s['id']}] {s['title']} — {s['location']}")
    if values.get("errors"):
        print("last turn's handled errors:")
        for e in values["errors"]:
            print(f"   ! {e}")


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.WARNING)

    if args.offline:
        set_llm(OfflineLLM())
    else:
        try:
            get_llm()  # fail early with a clear message if the model isn't configured
        except MissingModelError as exc:
            print(f"Error: {exc}")
            return 1
        except Exception as exc:  # e.g. missing provider package or API key
            print(f"Error: could not create the model '{config.MODEL}': {type(exc).__name__}: {exc}")
            print("Check MODEL and your API key in .env, or run with --offline.")
            return 1

    graph = build_graph(make_checkpointer(args.persist))
    thread_id = args.thread_id
    mode = "offline" if args.offline else config.MODEL
    print(f"Research Assistant ready (model: {mode}, thread: {thread_id}). Type /exit to quit.")

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question in ("/exit", "/quit"):
            break
        if question == "/new":
            thread_id = f"chat-{uuid.uuid4().hex[:6]}"
            print(f"Started a new conversation: {thread_id}")
            continue
        if question.startswith("/thread"):
            parts = question.split(maxsplit=1)
            if len(parts) == 2:
                thread_id = parts[1].strip()
            print(f"Current thread: {thread_id}")
            continue
        if question == "/state":
            print_state(graph, thread_id)
            continue

        answer = run_turn(graph, question, thread_id, verbose=args.verbose)
        print(f"\nAssistant:\n{answer}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
