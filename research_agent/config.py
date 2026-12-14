"""Central configuration for the research agent.

Every value can be overridden with an environment variable (or a line in .env),
so you can tune behaviour without touching the code.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # read .env in the project root, if present

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Folder with the local knowledge base used by the doc_retrieval tool.
KB_DIR = Path(os.getenv("KB_DIR", str(PROJECT_ROOT / "data" / "knowledge_base")))

# LLM in "provider:model" form, e.g. "openai:gpt-4o-mini" or
# "google_genai:gemini-2.5-flash". Passed to LangChain's init_chat_model.
MODEL = os.getenv("MODEL", "").strip()

# How many research rounds (planner -> researcher -> evaluator) a single user
# turn may use: 1 initial round + (MAX_RESEARCH_ROUNDS - 1) retries.
MAX_RESEARCH_ROUNDS = int(os.getenv("MAX_RESEARCH_ROUNDS", "3"))

# Seconds before a single tool call is abandoned (error case: API timeout).
TOOL_TIMEOUT_S = float(os.getenv("TOOL_TIMEOUT_S", "20"))

# Results each tool returns per query.
MAX_RESULTS_PER_TOOL = int(os.getenv("MAX_RESULTS_PER_TOOL", "4"))

# Upper bound on tool calls the planner may request in one round.
MAX_TOOL_CALLS_PER_ROUND = 4

# How many recent chat messages are shown to the LLM as context.
HISTORY_WINDOW = 8

# Each evidence snippet is cut to this many characters before reaching the LLM.
EVIDENCE_CHARS = 700

# ---- Safety limits on model calls (see llm.py) ---------------------------
# Spacing: stay under the provider's per-minute limit (Gemini free tier: 15/min).
LLM_REQUESTS_PER_MINUTE = float(os.getenv("LLM_REQUESTS_PER_MINUTE", "12"))
# Calls allowed back-to-back before spacing kicks in (one question uses ~3).
LLM_BURST = float(os.getenv("LLM_BURST", "3"))
# Retries for temporary errors (429 rate limit, 503 overloaded, timeouts).
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
LLM_MAX_RETRY_WAIT_S = float(os.getenv("LLM_MAX_RETRY_WAIT_S", "30"))
# Hard caps, counting every attempt including retries. A normal question uses
# 3 calls; the worst case with all research rounds is about 7.
LLM_MAX_CALLS_PER_QUESTION = int(os.getenv("LLM_MAX_CALLS_PER_QUESTION", "12"))
LLM_MAX_CALLS_PER_RUN = int(os.getenv("LLM_MAX_CALLS_PER_RUN", "100"))


def simulate_search_failure() -> bool:
    """True when SIMULATE_SEARCH_FAILURE=1 (used to demo graceful degradation).

    Read at call time (not import time) so the demo and tests can toggle it.
    """
    return os.getenv("SIMULATE_SEARCH_FAILURE", "0") == "1"
