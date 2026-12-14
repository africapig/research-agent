# Research Assistant Agent – Write-up

## 1. Architecture

```mermaid
flowchart LR
    START([START]) --> P[Planner]
    P -->|research needed| R[Researcher]
    P -->|answer already known| A[Responder]
    R -.-> W[(web_search)]
    R -.-> D[(doc_retrieval)]
    R -.-> X[(arxiv_search)]
    R -.-> K[(wikipedia_search)]
    R --> E[Evaluator]
    E -->|sufficient| A
    E -->|insufficient, rounds left| P
    E -->|insufficient, max rounds| A
    A --> END([END])
```

The agent is a LangGraph `StateGraph` with four nodes. I tried to make each node do one job, the way a
person would split up a research task:

- The **Planner** works out what the user is really asking. If they say "what are the risks of that?", it
  turns that into a full question using the earlier conversation. Then it decides whether any research is
  needed and, if so, picks one to four tool calls.
- The **Researcher** runs those calls. It doesn't use the LLM at all. Each source it finds gets a number
  that stays the same for the whole conversation, so [3] always points to the same link.
- The **Evaluator** checks whether what we found actually answers the question. If it doesn't, the graph
  goes back to the Planner with a note on what's missing. It gets three rounds at most.
- The **Responder** writes the answer with citations, and the code adds the matching source list.

State is saved by a checkpointer, one thread per conversation, so the agent remembers earlier turns. You can
use it from the terminal (`main.py`) or a Streamlit web app (`app.py`) that keeps a list of past chats and
shows each step as it runs.

## 2. Design decisions and trade-offs

**A planner instead of a free-running ReAct loop.** A ReAct agent decides on its own when to call tools and
when to stop. I went for a fixed plan → research → check loop because I was new to LangGraph and wanted to
see exactly what happened at each step. It's easier to log and test this way. The downside is that the model
can't chain one tool call off the result of another within the same round.

**Retrying through the planner, with a limit.** When the evidence is weak, the planner gets to rewrite its
searches rather than just running the same ones again. The three-round limit keeps cost under control. If
the evidence is still thin after that, the agent answers anyway and says so.

**Deciding what to remember.** Only the messages, the current topic and the list of sources carry over
between turns. Everything else (the plan, the evidence, the evaluation) is cleared at the start of each
question, so old search results can't leak into a new answer.

**Four tools that cover different ground.** Web search (Tavily, falling back to DuckDuckGo) for current
information, a small local knowledge base, arXiv for papers, and Wikipedia for background. For the local
documents I used BM25 keyword search rather than embeddings. It needs no extra API key or vector database,
but it misses synonyms.

**Treating errors as normal results.** Every tool call is wrapped so that a timeout or a bad response comes
back as a result with an error message instead of an exception. Each LLM step also has a simple fallback, so
one failing service doesn't break the whole chat.

**Easy to switch models and test.** The model is set in one line of `.env`, so Gemini, OpenAI and Claude all
work. I also wrote a small offline stand-in for the LLM, which lets the 56 tests run without API keys or
internet.

## 3. What I'd improve with more time

Right now the agent mostly reads search snippets. I'd like it to read the relevant parts of full pages. I'd
also add a check that each cited sentence is really backed by its source, and rank sources by how reliable
they are. For the local documents, I'd combine BM25 with embeddings and add PDF support. I'd build a small set
of test questions so I can tell whether a prompt change makes answers better or worse. On the app side,
answers could stream word by word, and chats could be stored in Postgres if several people used it.

## 4. One challenge and how I solved it

The hardest part wasn't the graph itself. It was the outside services failing once I started using the
agent for real.

The first live run failed on every model call with `404 NOT_FOUND`, because Google had retired the Gemini
model I had configured. Later, a test script was accidentally picked up by pytest and kept re-running
itself. It sent far more requests than I meant to and hit Gemini's free-tier limit of 15 requests a minute
(HTTP 429). Around the same time, arXiv started returning 429 errors too, and questions about research papers
came back with nothing.

The error handling helped here: the agent kept answering, and the step trace showed exactly which call had
failed. Switching to a current model took one line in `.env`. For the rate limits, I added three safeguards
around every model call: a rate limiter set to 12 calls a minute, automatic retries for temporary errors that
wait as long as the server asks, and hard caps of 12 calls per question and 100 per run. I also turned off
the library's own hidden retries so that every request is counted. For arXiv, the tool now waits 3 seconds
between requests (as arXiv's terms ask), retries once, caches results, and falls back to a web search
limited to arxiv.org. I fixed the pytest setting so the script can't be collected again and added a test for
each fix.

The main thing I took away is that an agent depends on services you don't control. Limits and fallbacks
need to be built in from the start, not added after the first failure.
