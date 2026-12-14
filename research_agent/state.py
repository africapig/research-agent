"""The agent's state: the shared "notebook" every node reads and writes.

LangGraph passes this dictionary from node to node. Each node returns only
the keys it wants to change, and LangGraph merges them in.

With a checkpointer, the WHOLE state is saved after every step and reloaded
on the next turn of the same thread_id. So each field is one of two kinds:

* Persistent (kept across turns): messages, topic, source_registry
* Per-turn (reset at the start of every turn): everything else

Per-turn fields have NO reducer (a new value overwrites the old one), which
lets `new_turn_input()` reset them simply by passing fresh values.
"""
from typing import Annotated, Literal

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class ToolCall(TypedDict):
    """One step of the planner's plan."""
    tool: str    # name in the tool registry, e.g. "web_search"
    query: str   # what to search for


class Source(TypedDict):
    """A source the agent has seen. IDs stay stable for the whole conversation,
    so citation [2] means the same thing in turn 1 and turn 5."""
    id: int
    title: str
    location: str                 # URL or file path
    type: Literal["web", "doc", "paper", "wiki"]


class Evidence(TypedDict):
    """A snippet found by a tool during the current turn."""
    source_id: int
    tool: str
    query: str
    title: str
    content: str


class Evaluation(TypedDict, total=False):
    sufficient: bool
    reason: str
    missing_info: str


class AgentState(TypedDict, total=False):
    # ---- Persistent across turns -------------------------------------
    # add_messages APPENDS new messages instead of overwriting the list.
    messages: Annotated[list[AnyMessage], add_messages]
    topic: str                      # overall research topic of the chat
    source_registry: list[Source]   # every source seen so far, deduplicated

    # ---- Per-turn (reset by new_turn_input) ---------------------------
    user_query: str                 # the raw user message
    resolved_query: str             # follow-up rewritten as a standalone question
    needs_research: bool            # planner's decision
    plan: list[ToolCall]            # tool calls for the current round
    evidence: list[Evidence]        # everything found this turn (all rounds)
    evaluation: Evaluation          # evaluator's verdict on the evidence
    iteration: int                  # research rounds completed this turn
    errors: list[str]               # problems handled gracefully this turn
    final_answer: str               # responder's output


def new_turn_input(question: str) -> dict:
    """Input for graph.invoke()/stream() at the start of each user turn.

    - `messages` is appended to the saved history (add_messages reducer).
    - Per-turn fields are overwritten with fresh values, i.e. reset.
    - Persistent fields (topic, source_registry) are left out on purpose,
      so the checkpointer's saved values are kept.
    """
    return {
        "messages": [HumanMessage(content=question)],
        "user_query": question,
        "resolved_query": "",
        "needs_research": False,
        "plan": [],
        "evidence": [],
        "evaluation": {},
        "iteration": 0,
        "errors": [],
        "final_answer": "",
    }
