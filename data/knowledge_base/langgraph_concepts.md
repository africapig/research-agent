# LangGraph Concepts

## What LangGraph is
LangGraph is an open-source Python and JavaScript library from the LangChain team for building stateful, multi-step LLM applications as graphs. Instead of writing one long chain of calls, the developer describes the application as nodes (steps) connected by edges (transitions). It is commonly used to build agents that loop, branch and remember previous interactions.

## State
The state is a shared data structure, usually a TypedDict, that every node can read. A node returns a partial update and LangGraph merges it into the state. Fields can have reducers that control how updates are merged; for example, the add_messages reducer appends new chat messages instead of replacing the list.

## Nodes and edges
A node is a regular Python function that receives the state and returns updates. A normal edge always moves from one node to another. A conditional edge calls a routing function that inspects the state and returns the name of the next node, which is how an agent makes decisions such as retrying a search or finishing. The special START and END markers define where execution begins and stops.

## Checkpointers and threads
When a graph is compiled with a checkpointer, LangGraph saves a snapshot of the state after every step. Each conversation is identified by a thread_id passed in the config. Invoking the graph again with the same thread_id continues from the saved state, which gives the agent memory across turns. In-memory checkpointers are suitable for development and tests, while SQLite or Postgres checkpointers keep state after the program restarts.

## Why use a graph
Graphs make agent behaviour explicit and inspectable. Developers can visualise the flow, unit-test routing logic, cap loops with counters, and add human approval steps. This structure is easier to debug than a free-running agent loop.
