"""Web UI for the research agent (Streamlit).

Run:  streamlit run app.py      (or double-click ui.bat on Windows)

It uses the same LangGraph agent as main.py. Chats and their history are read
back from the agent's checkpointer, so what you see is exactly what the agent
remembers for each conversation (thread_id).
"""
from __future__ import annotations

import html
import os
import re
import uuid

import streamlit as st

from research_agent import config, llm
from research_agent.chat_meta import ChatMeta
from research_agent.graph import build_graph, make_checkpointer
from research_agent.offline_llm import OfflineLLM
from research_agent.state import new_turn_input
from research_agent.tools import TOOLS

st.set_page_config(page_title="Research Assistant", page_icon="🔎", layout="wide")

EXAMPLES = [
    ("How can AI agents help in warehouse management systems?", ":material/warehouse:", "AI in warehouses"),
    ("Are there any research papers on multi-agent warehouse robots?", ":material/description:", "Find papers"),
    ("What is a manufacturing execution system?", ":material/factory:", "What is an MES?"),
]
NODE_ICONS = {"planner": "🧭", "researcher": "🔎", "evaluator": "⚖️", "responder": "✍️"}
BRAND_ICON = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="6.5"/><path d="M20 20l-4.2-4.2"/></svg>'
)
GRID_ICON = (
    '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#444" stroke-width="1.6" '
    'stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="6.5"/>'
    '<path d="M20 20l-4.2-4.2"/></svg>'
)

# --------------------------------------------------------------------- style

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp { font-family: 'Inter', system-ui, sans-serif; }
.stApp h1, .stApp h2, .stApp h3, .stMarkdown, button, textarea, input { font-family: inherit; }
header[data-testid="stHeader"] { background: transparent; }
.stMainBlockContainer { max-width: 900px; padding-top: 1.2rem; }

/* Sidebar */
section[data-testid="stSidebar"] { border-right: 1px solid #ececea; }
.ra-brand { display: flex; align-items: center; gap: .7rem; margin: .2rem 0 1.4rem; }
.ra-brand-icon { width: 38px; height: 38px; border-radius: 10px; background: #111; display: flex;
  align-items: center; justify-content: center; color: #fff; font-size: 1.05rem; }
.ra-brand-name { font-weight: 700; font-size: 1.05rem; letter-spacing: -0.01em; color: #111; }
.ra-label { font-size: .72rem; font-weight: 600; letter-spacing: .16em; color: #8a8a86;
  margin: 1.6rem 0 .5rem .6rem; }
.st-key-new_chat button { background: #fff; border: 1px solid #e4e4e1; border-radius: 12px;
  padding: .7rem .95rem; color: #111; box-shadow: 0 1px 2px rgba(0,0,0,.03); }
.st-key-new_chat button > div { width: 100%; justify-content: flex-start; }
.st-key-new_chat button > div::after { content: "→"; margin-left: auto; color: #9a9a96; }
.st-key-new_chat button p { font-weight: 600; font-size: 1rem; }
.st-key-settings_pop button, .st-key-tools_pop button { justify-content: flex-start; border-radius: 10px;
  padding: .5rem .75rem; color: #555; }
.st-key-settings_pop button > div, .st-key-tools_pop button > div { width: 100%; }
.st-key-settings_pop button > div > div:first-child,
.st-key-tools_pop button > div > div:first-child { flex: 1; justify-content: flex-start; }
.st-key-settings_pop button:hover, .st-key-tools_pop button:hover { background: #efefec; color: #111; }
.st-key-new_chat button:hover { border-color: #cfcfcb; color: #111; }
.st-key-chat_list button { justify-content: flex-start; text-align: left; border-radius: 10px;
  padding: .5rem .75rem; color: #555; min-height: 2.4rem; }
.st-key-chat_list button > div { justify-content: flex-start; width: 100%; overflow: hidden; }
.st-key-chat_list button p { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.st-key-chat_list button:hover { background: #efefec; color: #111; }
[class*="st-key-row-"] [data-testid="stHorizontalBlock"] { gap: .15rem; align-items: center; }
[class*="st-key-menu-"] button { padding: .15rem .3rem; min-height: 2rem; min-width: 2rem; color: #6b6b67;
  border-radius: 8px; justify-content: center; }
[class*="st-key-menu-"] button > div > div[aria-hidden="true"] { display: none; }  /* hide any chevron */
[class*="st-key-row-"] [class*="st-key-menu-"] { opacity: 0; transition: opacity .15s; }
[class*="st-key-row-"]:hover [class*="st-key-menu-"] { opacity: 1; }
[data-testid="stPopoverBody"] .stButton button { justify-content: flex-start; }
[data-testid="stPopoverBody"] [data-testid="stVerticalBlock"] { gap: .35rem; }
[data-testid="stPopoverBody"] hr { margin: .35rem 0; }
[data-testid="stPopoverBody"] .stButton button > div { width: 100%; justify-content: flex-start; }
[class*="st-key-delete-"] button { color: #b42318; }
[class*="st-key-confirm-delete-"] button { background: #b42318; border-color: #b42318; color: #fff; }
.ra-empty { color: #9a9a96; font-size: .88rem; margin-left: .7rem; }
.ra-footer { display: flex; align-items: center; gap: .7rem; border-top: 1px solid #e6e6e3;
  padding-top: 1rem; margin-top: 1.2rem; }
.ra-footer-icon { width: 36px; height: 36px; border: 1px solid #e4e4e1; border-radius: 10px; background: #fff;
  display: flex; align-items: center; justify-content: center; }
.ra-footer-name { font-weight: 600; color: #111; font-size: .92rem; }
.ra-footer-sub { color: #8a8a86; font-size: .8rem; }

/* Top bar */
.st-key-topbar { border-bottom: 1px solid #ececea; padding-bottom: .6rem; margin-bottom: 1rem; }
.ra-crumb { color: #8a8a86; font-size: .98rem; padding-top: .45rem; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis; }
.ra-crumb b { color: #111; font-weight: 500; }
.st-key-memory_pop { display: flex; justify-content: flex-end; }
.st-key-memory_pop button { color: #6b6b67; font-size: .88rem; border-radius: 10px; }
.st-key-memory_pop button:hover { background: #f3f3f1; color: #111; }

/* Empty state */
.ra-hero { text-align: center; margin-top: 9vh; }
.ra-hero-icon { width: 66px; height: 66px; border: 1px solid #e6e6e3; border-radius: 18px; background: #fafaf9;
  display: inline-flex; align-items: center; justify-content: center; }
.ra-eyebrow { letter-spacing: .2em; font-size: .74rem; font-weight: 600; color: #555; margin-top: 1.6rem; }
.ra-title { font-size: 3.1rem; font-weight: 700; letter-spacing: -0.04em; color: #111; margin: .5rem 0 .4rem;
  line-height: 1.15; }
.ra-title span { color: #c4c4c0; }
.ra-sub { color: #6b6b67; font-size: 1.08rem; line-height: 1.75; margin-bottom: 1.6rem; }
.ra-foot { text-align: center; color: #8a8a86; font-size: .85rem; margin-top: 12vh; }
.st-key-hero_input [data-testid="stChatInput"] > div { border-radius: 18px; border: 1px solid #e2e2df;
  box-shadow: 0 2px 6px rgba(0,0,0,.04); background: #fff; padding: .45rem .45rem .45rem .7rem; }
.st-key-chips { margin-top: .9rem; }
.st-key-chips button { border-radius: 10px; border: 1px solid #e6e6e3; background: #fff; color: #555;
  font-size: .9rem; }
.st-key-chips button:hover { border-color: #cfcfcb; color: #111; }

/* Chat input + messages */
[data-testid="stChatInputSubmitButton"] { background: #111 !important; border-radius: 12px !important; }
[data-testid="stChatInputSubmitButton"] svg { fill: #fff !important; color: #fff !important; }
[data-testid="stBottom"] [data-testid="stChatInput"] > div { border-radius: 16px; border: 1px solid #e2e2df;
  background: #fff; box-shadow: 0 2px 6px rgba(0,0,0,.04); }
[data-testid="stBottomBlockContainer"] { max-width: 900px; margin: 0 auto; }
[data-testid="stChatMessage"] { padding: .9rem 1rem; border-radius: 16px; }
/* Your questions: grey bubbles on the right, like a chat app (answers stay full width on the left) */
[data-testid="stLayoutWrapper"]:has(> [data-testid="stChatMessage"] [aria-label="Chat message from user"]) {
  margin-left: auto; max-width: 78%; }
[data-testid="stChatMessage"]:has(> [aria-label="Chat message from user"]) {
  background: #f0f0ee; margin-left: auto; padding: .75rem 1.1rem; border-radius: 18px 18px 6px 18px; }
[data-testid="stChatMessage"]:has(> [aria-label="Chat message from user"]) > [data-testid="stChatMessageAvatarCustom"] {
  display: none; }
[data-testid="stChatMessage"]:has(> [aria-label="Chat message from assistant"]) { background: transparent; }
[data-testid="stExpander"] details { border-radius: 12px; border-color: #ececea; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------ setup / state

@st.cache_resource
def get_graph(persist: bool):
    """One compiled graph (and checkpointer) per server process, reused across reruns."""
    return build_graph(make_checkpointer("chats.sqlite" if persist else None))


def new_thread_id() -> str:
    return f"web-{uuid.uuid4().hex[:6]}"


ss = st.session_state
ss.setdefault("thread_id", new_thread_id())
ss.setdefault("traces", {})          # thread_id -> {assistant message index: [step lines]}
ss.setdefault("paths", {})           # thread_id -> nodes visited in that chat's latest turn
# Settings switches get their starting value from DEFAULTS (passed to the widget itself), so a switch
# inside a closed pop-up always shows its real value. setting() reads the current value anywhere.
DEFAULTS = {"offline": not bool(config.MODEL), "simulate_outage": False, "show_steps": True, "persist": False}


def setting(name: str) -> bool:
    return bool(ss.get(name, DEFAULTS[name]))


ss.setdefault("pending", None)       # question waiting to be answered after a rerun
ss.setdefault("confirm_delete", None)  # chat whose "Delete" was clicked once (waiting for confirmation)


def start_new_conversation() -> None:
    ss.thread_id = new_thread_id()


def open_conversation(thread_id: str) -> None:
    ss.thread_id = thread_id


def ask_example(question: str) -> None:
    ss.pending = question


@st.cache_resource
def get_chat_meta(persist: bool) -> ChatMeta:
    """Pinned / archived / renamed flags for each chat (saved next to chats.sqlite when persisting)."""
    return ChatMeta("chats_meta.json" if persist else None)


def toggle_pin(meta: ChatMeta, thread_id: str) -> None:
    meta.update(thread_id, pinned=not meta.get(thread_id).get("pinned"))


def toggle_archive(meta: ChatMeta, thread_id: str) -> None:
    meta.update(thread_id, archived=not meta.get(thread_id).get("archived"))


def rename_chat(meta: ChatMeta, thread_id: str) -> None:
    name = (ss.get(f"rename-input-{thread_id}") or "").strip()
    meta.update(thread_id, title=name or None)  # an empty name goes back to the first question


def ask_delete(thread_id: str) -> None:
    ss.confirm_delete = thread_id


def cancel_delete() -> None:
    ss.confirm_delete = None


def delete_chat(graph, meta: ChatMeta, thread_id: str) -> None:
    """Permanently remove a chat and everything the agent remembered in it."""
    graph.checkpointer.delete_thread(thread_id)
    meta.remove(thread_id)
    ss.traces.pop(thread_id, None)
    ss.paths.pop(thread_id, None)
    ss.confirm_delete = None
    if ss.thread_id == thread_id:
        start_new_conversation()


def list_conversations(graph, meta: ChatMeta) -> list[dict]:
    """Every conversation saved by the checkpointer, newest first, titled by its name or first question."""
    latest: dict[str, str] = {}
    for item in graph.checkpointer.list(None):
        thread = item.config["configurable"]["thread_id"]
        latest[thread] = max(latest.get(thread, ""), item.checkpoint.get("ts", ""))
    conversations = []
    for thread, ts in latest.items():
        messages = graph.get_state({"configurable": {"thread_id": thread}}).values.get("messages", [])
        first_question = next((m.content for m in messages if m.type == "human"), None)
        if first_question:  # skip empty conversations
            info = meta.get(thread)
            full_title = info.get("title") or first_question
            title = full_title if len(full_title) <= 45 else full_title[:44].rstrip() + "…"
            conversations.append({
                "id": thread, "title": title, "full_title": full_title, "ts": ts, "messages": len(messages),
                "pinned": bool(info.get("pinned")), "archived": bool(info.get("archived")),
            })
    return sorted(conversations, key=lambda c: c["ts"], reverse=True)


# Apply the model choice before anything runs.
if setting("offline") and not isinstance(llm.active_llm(), OfflineLLM):
    llm.set_llm(OfflineLLM())
elif not setting("offline") and isinstance(llm.active_llm(), OfflineLLM):
    llm.set_llm(None)  # the real model is created on the next call
os.environ["SIMULATE_SEARCH_FAILURE"] = "1" if setting("simulate_outage") else "0"

graph = get_graph(setting("persist"))
meta = get_chat_meta(setting("persist"))
run_config = {"configurable": {"thread_id": ss.thread_id}}
model_name = "offline stand-in" if setting("offline") else (config.MODEL.split(":", 1)[-1] or "no model set")


# ----------------------------------------------------------------- helpers

def describe(node: str, update: dict) -> list[str]:
    """Markdown lines describing what a node just did."""
    icon = NODE_ICONS.get(node, "•")
    if node == "planner":
        lines = [f"{icon} **Planner**: standalone question: _{update.get('resolved_query', '')}_"]
        if update.get("needs_research"):
            calls = ", ".join(f"`{c['tool']}('{c['query']}')`" for c in update.get("plan", []))
            lines.append(f"  research needed → plan: {calls}")
        else:
            lines.append("  no new research needed → straight to the responder")
        return lines
    if node == "researcher":
        return [f"{icon} **Researcher**: round {update.get('iteration')}: "
                f"{len(update.get('evidence', []))} evidence item(s), "
                f"{len(update.get('source_registry', []))} source(s) known"]
    if node == "evaluator":
        ev = update.get("evaluation", {})
        verdict = "✅ sufficient" if ev.get("sufficient") else "❌ not sufficient, will retry"
        return [f"{icon} **Evaluator**: {verdict}: {ev.get('reason', '')}"]
    if node == "responder":
        return [f"{icon} **Responder**: answer written ({len(update.get('final_answer', ''))} characters)"]
    return [f"• {node}"]


def answer_markdown(text: str) -> str:
    """Turn the agent's plain-text answer into Markdown with clickable sources."""
    body, _, sources = text.partition("\n\nSources:\n")
    body = body.replace("\n", "  \n")  # keep the agent's line breaks
    if not sources:
        return body
    items = []
    for line in sources.splitlines():
        match = re.match(r"\[(\d+)\] (.+?) — (\S+)$", line.strip())
        if match:
            num, title, location = match.groups()
            link = f"[{location}]({location})" if location.startswith("http") else f"`{location}`"
            items.append(f"- **[{num}]** {title}  \n  {link}")
        elif line.strip():
            items.append(f"- {line.strip()}")
    return body + "\n\n**Sources**\n\n" + "\n".join(items)


def graph_dot(path: list[str]) -> str:
    """Graphviz picture of the agent, with the last turn's path highlighted."""
    visited = set(path)

    def node(name: str, label: str) -> str:
        on = name in visited
        style = 'fillcolor="#111111", fontcolor="#ffffff", color="#111111"' if on else \
            'fillcolor="#f5f5f3", fontcolor="#555555", color="#d6d6d2"'
        return f'{name} [label="{label}", shape=box, style="rounded,filled", {style}];'

    def edge(a: str, b: str, label: str = "", dashed: bool = False) -> str:
        on = any(x == a and y == b for x, y in zip(path, path[1:])) or (a == "START" and path[:1] == [b])
        on = on or (b == "END" and path[-1:] == [a])
        attrs = [f'label="{label}"', 'fontcolor="#8a8a86"'] if label else []
        attrs.append('color="#111111", penwidth=2' if on else 'color="#cfcfcb"')
        if dashed:
            attrs.append("style=dashed")
        return f"{a} -> {b} [{', '.join(attrs)}, fontsize=10];"

    return "\n".join([
        "digraph G { rankdir=LR; bgcolor=transparent; node [fontname=Helvetica, fontsize=11];",
        'START [shape=circle, label="start", width=0.5, style=filled, fillcolor="#f5f5f3", color="#d6d6d2"];',
        'END [shape=doublecircle, label="end", width=0.4, style=filled, fillcolor="#f5f5f3", color="#d6d6d2"];',
        node("planner", "🧭 Planner"), node("researcher", "🔎 Researcher"),
        node("evaluator", "⚖️ Evaluator"), node("responder", "✍️ Responder"),
        edge("START", "planner"),
        edge("planner", "researcher", "needs research", dashed=True),
        edge("planner", "responder", "already known", dashed=True),
        edge("researcher", "evaluator"),
        edge("evaluator", "responder", "sufficient", dashed=True),
        edge("evaluator", "planner", "retry", dashed=True),
        edge("responder", "END"),
        "}",
    ])


def run_question(question: str) -> None:
    """Run one turn, showing the agent's steps live, then store the trace."""
    with st.chat_message("user", avatar=":material/person:", width="content"):
        st.markdown(question)
    with st.chat_message("assistant", avatar=":material/travel_explore:"):
        lines, path, seen_errors = [], [], set()
        with st.status("Researching…", expanded=setting("show_steps")) as status:
            try:
                for chunk in graph.stream(new_turn_input(question), run_config, stream_mode="updates"):
                    for node_name, update in chunk.items():
                        update = update or {}
                        path.append(node_name)
                        for line in describe(node_name, update):
                            lines.append(line)
                            status.markdown(line)
                        for err in update.get("errors", []):
                            if err not in seen_errors:
                                seen_errors.add(err)
                                lines.append(f"⚠️ handled: {err}")
                                status.markdown(f"⚠️ handled: {err}")
                status.update(label=f"Done: {' → '.join(path)}", state="complete", expanded=False)
            except Exception as exc:  # noqa: BLE001 - never crash the page
                status.update(label="Something went wrong", state="error")
                st.error(f"{type(exc).__name__}: {exc}")
                return
    n_messages = len(graph.get_state(run_config).values.get("messages", []))
    ss.traces.setdefault(ss.thread_id, {})[n_messages - 1] = lines
    ss.paths[ss.thread_id] = path


# ----------------------------------------------------------------- sidebar

with st.sidebar:
    st.markdown(f'<div class="ra-brand"><div class="ra-brand-icon">{BRAND_ICON}</div>'
                '<div class="ra-brand-name">Research Assistant</div></div>', unsafe_allow_html=True)
    st.button("New chat", key="new_chat", icon=":material/add:", on_click=start_new_conversation, width="stretch")
    chat_list_box = st.container(key="chat_list")  # filled at the end of the script

    st.markdown('<div class="ra-label">WORKSPACE</div>', unsafe_allow_html=True)
    with st.popover("Settings", icon=":material/tune:", type="tertiary", width="stretch", key="settings_pop"):
        st.toggle("Offline mode (no API calls)", key="offline", value=DEFAULTS["offline"])
        st.toggle("Simulate web search outage", key="simulate_outage", value=DEFAULTS["simulate_outage"],
                  help="Makes web search fail on purpose to show error handling.")
        st.toggle("Show agent steps while working", key="show_steps", value=DEFAULTS["show_steps"])
        st.toggle("Save chats to disk (chats.sqlite)", key="persist", value=DEFAULTS["persist"],
                  help="Keeps all chats and their memory after restarting the app.")
    with st.popover("Tools", icon=":material/construction:", type="tertiary", width="stretch", key="tools_pop"):
        for name, spec in TOOLS.items():
            st.markdown(f"**{name}**: {spec.description}")

    st.markdown(
        f'<div class="ra-footer"><div class="ra-footer-icon">{GRID_ICON.replace("26", "18")}</div>'
        f'<div><div class="ra-footer-name">LangGraph research agent</div>'
        f'<div class="ra-footer-sub">{html.escape(model_name)}</div></div></div>',
        unsafe_allow_html=True,
    )

# -------------------------------------------------------------------- main

state = graph.get_state(run_config).values
messages = state.get("messages", [])

if not messages and not ss.pending:
    # ---- empty chat: centred welcome, inline input and example chips
    st.markdown(
        f'<div class="ra-hero"><div class="ra-hero-icon">{GRID_ICON}</div>'
        '<div class="ra-eyebrow">RESEARCH ASSISTANT</div>'
        '<div class="ra-title">What do you want to research<span>.</span></div>'
        '<div class="ra-sub">Ask a question and get an answer with sources,<br>'
        'from the web, your documents, arXiv and Wikipedia.</div></div>',
        unsafe_allow_html=True,
    )
    _, middle, _ = st.columns([1, 6, 1])
    with middle:
        with st.container(key="hero_input"):
            first_question = st.chat_input("Ask a research question", key="hero_q")
        with st.container(key="chips"):
            chip_columns = st.columns(len(EXAMPLES))
            for i, (question, icon, label) in enumerate(EXAMPLES):
                chip_columns[i].button(label, key=f"example-{i}", icon=icon, on_click=ask_example,
                                       args=(question,), width="stretch")
    st.markdown('<div class="ra-foot">A simpler space for everyday research.</div>', unsafe_allow_html=True)
    if first_question:
        ss.pending = first_question
        st.rerun()
else:
    # ---- chat view: breadcrumb bar, history, input at the bottom
    first = meta.get(ss.thread_id).get("title") or next(
        (m.content for m in messages if m.type == "human"), ss.pending or "New chat")
    title = first if len(first) <= 60 else first[:59].rstrip() + "…"
    per_question, _ = llm.calls_made()
    with st.container(key="topbar"):
        left, right = st.columns([3, 2], vertical_alignment="center")
        left.markdown(f'<div class="ra-crumb">Research &nbsp;›&nbsp; <b>{html.escape(title)}</b></div>',
                      unsafe_allow_html=True)
        memory_label = f"{len(messages)} messages · {len(state.get('source_registry', []))} sources"
        with right:
            with st.popover(memory_label, icon=":material/memory:", type="tertiary", key="memory_pop"):
                st.markdown("**What the agent remembers in this chat**")
                st.markdown(
                    f"- Messages saved: **{len(messages)}**\n"
                    f"- Sources known: **{len(state.get('source_registry', []))}**\n"
                    f"- Topic: {state.get('topic') or '–'}\n"
                    f"- Model calls, last question: **{per_question} / {config.LLM_MAX_CALLS_PER_QUESTION}**\n"
                    f"- Conversation ID (thread_id): `{ss.thread_id}`"
                )
                for src in state.get("source_registry", []):
                    location = src["location"]
                    shown = f"[{location}]({location})" if location.startswith("http") else f"`{location}`"
                    st.markdown(f"**[{src['id']}]** {src['title']}  \n{shown}")

    traces = ss.traces.get(ss.thread_id, {})
    for index, message in enumerate(messages):
        if message.type == "human":
            with st.chat_message("user", avatar=":material/person:", width="content"):
                st.markdown(message.content)
        else:
            with st.chat_message("assistant", avatar=":material/travel_explore:"):
                if index in traces:
                    with st.expander("Agent steps", icon=":material/account_tree:"):
                        st.markdown("\n\n".join(traces[index]))
                st.markdown(answer_markdown(message.content))

    if ss.pending:  # a question from the welcome screen or an example chip
        question, ss.pending = ss.pending, None
        run_question(question)
        st.rerun()

    if messages and ss.paths.get(ss.thread_id):
        with st.expander("How the agent answered the last question", icon=":material/schema:"):
            st.graphviz_chart(graph_dot(ss.paths[ss.thread_id]), width="stretch")

    follow_up = st.chat_input("Ask a follow-up or a new research question…", key="chat_q")
    if follow_up:
        run_question(follow_up)
        st.rerun()

# ------------------------------------------------------- sidebar: chat list

def chat_row(conv: dict) -> None:
    """One chat in the sidebar: its name, plus a ⋯ menu with Pin, Rename, Archive and Delete."""
    thread = conv["id"]
    with st.container(key=f"row-{thread}"):
        name_col, menu_col = st.columns([7, 1], vertical_alignment="center")
        name_col.button(conv["title"], key=f"chat-{thread}", on_click=open_conversation, args=(thread,),
                        type="tertiary", help=f"{conv['messages']} messages · id: {thread}", width="stretch")
        with menu_col.popover("", icon=":material/more_horiz:", key=f"menu-{thread}", type="tertiary",
                              help="Chat options"):
            st.button("Unpin" if conv["pinned"] else "Pin", key=f"pin-{thread}", icon=":material/keep:",
                      type="tertiary", on_click=toggle_pin, args=(meta, thread), width="stretch")
            st.text_input("Rename", value=conv["full_title"], key=f"rename-input-{thread}", max_chars=80)
            st.button("Save name", key=f"rename-{thread}", icon=":material/edit:", type="tertiary",
                      on_click=rename_chat, args=(meta, thread), width="stretch")
            st.button("Unarchive" if conv["archived"] else "Archive", key=f"archive-{thread}",
                      icon=":material/unarchive:" if conv["archived"] else ":material/archive:",
                      type="tertiary", on_click=toggle_archive, args=(meta, thread), width="stretch")
            st.divider()
            if ss.confirm_delete == thread:
                st.caption("Delete this chat and everything the agent remembers in it? This can't be undone.")
                confirm_col, cancel_col = st.columns(2)
                confirm_col.button("Delete", key=f"confirm-delete-{thread}", type="primary", on_click=delete_chat,
                                   args=(graph, meta, thread), width="stretch")
                cancel_col.button("Cancel", key=f"cancel-delete-{thread}", on_click=cancel_delete, width="stretch")
            else:
                st.button("Delete", key=f"delete-{thread}", icon=":material/delete:", type="tertiary",
                          on_click=ask_delete, args=(thread,), width="stretch")


with chat_list_box:
    conversations = list_conversations(graph, meta)
    pinned = [c for c in conversations if c["pinned"] and not c["archived"]]
    recent = [c for c in conversations if not c["pinned"] and not c["archived"]]
    archived = [c for c in conversations if c["archived"]]
    if pinned:
        st.markdown('<div class="ra-label">PINNED</div>', unsafe_allow_html=True)
        for conv in pinned:
            chat_row(conv)
    st.markdown('<div class="ra-label">CHATS</div>', unsafe_allow_html=True)
    if not recent:
        st.markdown('<div class="ra-empty">No chats yet</div>', unsafe_allow_html=True)
    for conv in recent:
        chat_row(conv)
    if archived:
        with st.expander(f"Archived ({len(archived)})", icon=":material/inventory_2:"):
            for conv in archived:
                chat_row(conv)
    # Highlight the open chat like a selected menu item, and always show its ⋯ menu.
    st.markdown(
        f"<style>.st-key-chat-{ss.thread_id} button {{ background: #ebebe8; color: #111; font-weight: 500; }}"
        f".st-key-row-{ss.thread_id} [class*='st-key-menu-'] {{ opacity: 1; }}</style>",
        unsafe_allow_html=True,
    )
