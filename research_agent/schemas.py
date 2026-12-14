"""Pydantic models the LLM must fill in (structured output).

All fields are required (no defaults) because some providers' strict
structured-output modes reject optional fields.

Using structured output instead of free text means the planner and evaluator
return data our code can rely on, e.g. plan.tool_calls is always a list.
"""
from pydantic import BaseModel, Field


class PlannedToolCall(BaseModel):
    tool: str = Field(description="Tool name: 'web_search', 'doc_retrieval', 'arxiv_search' or 'wikipedia_search'.")
    query: str = Field(description="A short, specific search query (3-10 words).")


class Plan(BaseModel):
    resolved_query: str = Field(
        description="The user's latest message rewritten as a standalone question. "
        "Replace words like 'it', 'that' or 'they' with what they refer to in the conversation."
    )
    topic: str = Field(description="Short name of the overall research topic (2-6 words).")
    needs_research: bool = Field(
        description="True if new information must be looked up. False if the answer is already "
        "in the conversation (summarize, rephrase, list sources) or the message is small talk."
    )
    tool_calls: list[PlannedToolCall] = Field(
        description="1-4 tool calls when needs_research is true, otherwise an empty list.",
    )


class EvaluationResult(BaseModel):
    sufficient: bool = Field(description="True if the evidence covers the main points of the question.")
    reason: str = Field(description="One sentence explaining the verdict.")
    missing_info: str = Field(description="What is still missing; empty string if sufficient.")
