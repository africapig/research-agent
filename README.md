# Research Assistant Agent (LangGraph)

A multi-turn research assistant built with [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview).
Give it a topic or a follow-up question; it plans searches, picks from four tools (web search, a local
knowledge base, arXiv papers and Wikipedia), checks whether the evidence is good enough (and searches again if not), and answers
with numbered citations. Conversation state is kept across turns with a LangGraph checkpointer.

Example (abridged, `--verbose`):

```
You: How can AI agents help in warehouse management systems?
→ planner     research needed: yes → web_search(...), doc_retrieval(...)
→ researcher  round 1: 7 evidence item(s)
→ evaluator   sufficient
→ responder   answer written
Assistant: ... AI agents can answer stock questions in natural language [3] ...
Sources:
[3] AI in Manufacturing and Warehousing – AI agents for operations — data/knowledge_base/...
```

## Features

| Requirement | Where |
|---|---|
| Takes a research topic / follow-up question | `main.py` chat loop |
| 4 tools: web search (Tavily → DuckDuckGo), local document retrieval (BM25), arXiv paper search (rate-limit aware, with an arxiv.org web-search fallback), Wikipedia | `research_agent/tools/` |
| Simple tool-calling mechanism (LLM emits `{tool, query}`, registry dispatches) | `tools/registry.py`, `nodes/planner.py`, `nodes/researcher.py` |
| 4 nodes: planner, researcher, evaluator, responder | `research_agent/nodes/` |
| Conditional edges (skip research; retry until sufficient or max rounds) | `research_agent/routing.py` |
| State management with `TypedDict` + reducers | `research_agent/state.py` |
| State persistence between turns (`InMemorySaver`, optional `SqliteSaver`) | `research_agent/graph.py` |
| Cited sources with stable IDs across turns | `nodes/researcher.py`, `nodes/responder.py` |
| Graceful error handling (timeouts, empty results, invalid input, unknown tool, provider fallback, LLM failure) | `tools/base.py`, every node |
| Safety limits on model calls: rate limiter (12/min), retry on 429/503, hard caps per question and per run | `research_agent/llm.py` |
| Web UI (Streamlit): chat, live agent steps, sources, graph path, memory and call counters | `app.py` |
| Tests (56, no API key or internet needed) | `tests/` |

Architecture diagram and state design: [`docs/architecture.md`](docs/architecture.md).
Write-up (2 pages): [`docs/Writeup.pdf`](docs/Writeup.pdf), source in [`docs/writeup.md`](docs/writeup.md).

## Web UI

```bash
streamlit run app.py        # Windows: double-click ui.bat
```

Opens http://localhost:8531 with a chat, the agent's steps shown live (planner → researcher →
evaluator → responder, tool calls and handled errors), clickable sources, a diagram of the graph
with the last question's path highlighted, and a sidebar with a list of all your chats (click one to
reopen it with its memory; the ⋯ menu can pin, rename, archive or delete a chat; with "Save chats to
disk" the chats and these options survive restarts), saved messages and
sources, model calls used, and switches for offline mode and a simulated web-search outage. It uses
the same agent as the command line; chat history is read back from the checkpointed state.

## Windows quick start (double-click)

1. `setup.bat` – finds Python 3.10+, creates a virtual environment in
   `%USERPROFILE%\.venvs\research-agent` (outside OneDrive), installs packages, runs the tests.
2. Edit `.env` – set `MODEL` and your API key.
3. `ui.bat` – web UI in your browser. `run.bat` – chat in the terminal (verbose).
   `run-offline.bat` – terminal chat without an API key. `demo.bat` – scripted demo.

## Setup

Requires Python 3.10+.

```bash
git clone <your-repo-url> research-agent
cd research-agent
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
```

Then edit `.env`:

- `MODEL` – any chat model in `provider:model` form, e.g. `openai:gpt-4o-mini`,
  `anthropic:claude-haiku-5-5` or `google_genai:gemini-3.5-flash-lite`, plus the matching API key
  (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or `GOOGLE_API_KEY`).
- `TAVILY_API_KEY` – optional. Without it, web search uses DuckDuckGo (no key needed).
- arXiv and Wikipedia need no keys.

## Run

```bash
python main.py --verbose          # chat, showing each graph step and tool call
python main.py                    # chat, answers only
python main.py --offline          # no API key: rule-based stand-in model (tests the plumbing)
python main.py --persist chats.sqlite --thread-id work   # memory survives restarts
```

Chat commands: `/state` (what the agent remembers), `/new` (new conversation),
`/thread NAME` (switch conversation), `/exit`.

### Demo script

```bash
python scripts/demo.py            # 6 scripted steps covering every demo requirement
python scripts/demo.py --pause    # wait for Enter between steps (for recording)
python scripts/demo.py --offline  # without an API key
```

It shows: a multi-step query with tool calls, a follow-up that relies on memory, a follow-up where the
planner picks the arXiv tool, a "summarize" turn
that skips research (conditional edge), a simulated web-search outage handled gracefully, and a new
`thread_id` starting with empty memory.

### Tests

```bash
pytest -q
```

Tests use the offline model and a fake web search, so they run without keys or internet.

## Project structure

```
research-agent/
├── main.py                     # interactive CLI
├── app.py                      # web UI (Streamlit)
├── research_agent/
│   ├── config.py               # settings (env-overridable)
│   ├── state.py                # AgentState + new_turn_input()
│   ├── schemas.py              # Pydantic models for structured LLM output
│   ├── prompts.py              # all prompts
│   ├── llm.py                  # model factory (init_chat_model)
│   ├── offline_llm.py          # rule-based stand-in model for tests / --offline
│   ├── graph.py                # nodes + edges + checkpointer
│   ├── routing.py              # conditional-edge functions
│   ├── runner.py               # runs one turn, prints steps in verbose mode
│   ├── nodes/                  # planner, researcher, evaluator, responder
│   └── tools/                  # base (safe_call), registry, web_search, doc_retrieval,
│                               # arxiv_search, wikipedia_search, http (stdlib helper)
├── data/knowledge_base/        # local documents for doc_retrieval
├── scripts/demo.py
├── tests/
└── docs/                       # architecture.md, writeup.md, Writeup.pdf
```

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `MODEL` | – | `provider:model` passed to `init_chat_model` |
| `TAVILY_API_KEY` | – | enables Tavily; otherwise DuckDuckGo |
| `MAX_RESEARCH_ROUNDS` | 3 | research rounds per turn (1 + 2 retries) |
| `TOOL_TIMEOUT_S` | 20 | per tool call |
| `MAX_RESULTS_PER_TOOL` | 4 | results per tool call |
| `SIMULATE_SEARCH_FAILURE` | 0 | `1` = make web search fail (error-handling demo) |
| `LLM_REQUESTS_PER_MINUTE` | 12 | model calls are spaced to stay under this (Gemini free tier allows 15) |
| `LLM_BURST` | 3 | calls allowed back-to-back before spacing starts |
| `LLM_MAX_RETRIES` | 2 | retries for temporary errors (429, 503, timeouts) |
| `LLM_MAX_CALLS_PER_QUESTION` | 12 | hard cap per question, retries included (normal use: 3) |
| `LLM_MAX_CALLS_PER_RUN` | 100 | hard cap per program run |
| `KB_DIR` | `data/knowledge_base` | knowledge base folder |
