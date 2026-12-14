"""Web UI (app.py), driven with Streamlit's AppTest: offline model, fake search, no network."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")
WAREHOUSE_Q = "How can AI agents help in warehouse management systems?"


def start_app():
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert next(t for t in at.toggle if t.label.startswith("Offline")).value  # never call a real model
    assert not at.exception, at.exception
    return at


def page_text(at) -> str:
    return "\n".join(m.value for m in at.markdown)


def roles(at) -> list[str]:
    return [m.name for m in at.chat_message]


def test_welcome_screen_shows_input_chips_and_settings():
    at = start_app()
    assert "What do you want to research" in page_text(at)
    assert [c.key for c in at.chat_input] == ["hero_q"]
    assert {f"example-{i}" for i in range(3)} <= {b.key for b in at.button}
    assert {t.label for t in at.toggle} >= {"Offline mode (no API calls)", "Simulate web search outage"}


def test_ask_follow_up_and_new_chat():
    at = start_app()
    at.chat_input(key="hero_q").set_value(WAREHOUSE_Q).run()
    assert not at.exception, at.exception
    assert roles(at) == ["user", "assistant"]
    assert "**Sources**" in page_text(at) and "knowledge_base" in page_text(at)
    assert "Messages saved: **2**" in page_text(at)

    at.chat_input(key="chat_q").set_value("What are the main risks of doing that?").run()
    assert roles(at) == ["user", "assistant", "user", "assistant"]
    assert "Messages saved: **4**" in page_text(at)

    thread_before = at.session_state["thread_id"]
    at.button(key="new_chat").click().run()
    assert at.session_state["thread_id"] != thread_before
    assert roles(at) == [] and "What do you want to research" in page_text(at)


def test_example_chip_runs_a_question():
    at = start_app()
    at.button(key="example-2").click().run()
    assert not at.exception, at.exception
    assert roles(at) == ["user", "assistant"]
    assert at.chat_message[0].markdown[0].value == "What is a manufacturing execution system?"


def test_simulated_outage_still_answers():
    at = start_app()
    next(t for t in at.toggle if t.label == "Simulate web search outage").set_value(True).run()
    at.chat_input(key="hero_q").set_value(WAREHOUSE_Q).run()
    assert not at.exception, at.exception
    assert roles(at) == ["user", "assistant"]
    assert "Simulated web search outage" in page_text(at)  # shown in "Agent steps"


def test_sidebar_lists_chats_and_reopens_them():
    at = start_app()
    at.chat_input(key="hero_q").set_value(WAREHOUSE_Q).run()
    first_thread = at.session_state["thread_id"]
    at.button(key="new_chat").click().run()
    at.chat_input(key="hero_q").set_value("What is a manufacturing execution system?").run()
    second_thread = at.session_state["thread_id"]

    # Other tests share the same in-memory store, so look only at this test's two chats.
    wanted = (f"chat-{first_thread}", f"chat-{second_thread}")
    titles = [b.label for b in at.button if b.key in wanted]
    assert titles == ["What is a manufacturing execution system?",       # newest first
                      "How can AI agents help in warehouse manageme…"]   # long titles shortened

    at.button(key=f"chat-{first_thread}").click().run()
    assert at.session_state["thread_id"] == first_thread
    assert at.chat_message[0].markdown[0].value == WAREHOUSE_Q
    assert "Messages saved: **2**" in page_text(at)  # the reopened chat's own memory


def test_sources_keep_their_real_numbers():
    """Citation [22] must be shown as [22], not renumbered by Markdown."""
    source = Path(APP).read_text(encoding="utf-8")
    helpers = source[source.index("def answer_markdown"):source.index("def graph_dot")]
    namespace = {}
    exec("import re\n" + helpers, namespace)
    answer = "Text [19][22].\n\nSources:\n[19] First — https://a.example\n[22] Second — https://b.example"
    rendered = namespace["answer_markdown"](answer)
    assert "**[19]** First" in rendered and "**[22]** Second" in rendered
    assert "\n20." not in rendered and "\n1." not in rendered


def chat_labels(at, *threads):
    """Sidebar chat names for the given threads, in the order they appear."""
    keys = [f"chat-{t}" for t in threads]
    return [b.label for b in at.button if b.key in keys]


def two_chats(at):
    at.chat_input(key="hero_q").set_value(WAREHOUSE_Q).run()
    first = at.session_state["thread_id"]
    at.button(key="new_chat").click().run()
    at.chat_input(key="hero_q").set_value("What is a manufacturing execution system?").run()
    return first, at.session_state["thread_id"]


def test_pin_moves_chat_to_top():
    at = start_app()
    first, second = two_chats(at)
    assert chat_labels(at, first, second)[0].startswith("What is a manufacturing")  # newest first
    at.button(key=f"pin-{first}").click().run()
    assert chat_labels(at, first, second)[0].startswith("How can AI agents")       # pinned goes on top
    assert "PINNED" in page_text(at)
    assert at.button(key=f"pin-{first}").label == "Unpin"


def test_rename_changes_sidebar_and_breadcrumb():
    at = start_app()
    first, _ = two_chats(at)
    at.text_input(key=f"rename-input-{first}").set_value("Warehouse AI ideas")
    at.button(key=f"rename-{first}").click().run()
    assert chat_labels(at, first) == ["Warehouse AI ideas"]
    at.button(key=f"chat-{first}").click().run()
    assert "Warehouse AI ideas" in page_text(at)  # breadcrumb uses the new name


def test_archive_hides_chat_from_main_list():
    at = start_app()
    first, second = two_chats(at)
    at.button(key=f"archive-{first}").click().run()
    assert at.button(key=f"archive-{first}").label == "Unarchive"
    assert any(e.label.startswith("Archived (") for e in at.expander)
    at.button(key=f"archive-{first}").click().run()  # unarchive
    assert at.button(key=f"archive-{first}").label == "Archive"


def test_delete_asks_first_then_removes_chat_and_memory():
    at = start_app()
    first, second = two_chats(at)  # second is the open chat
    at.button(key=f"delete-{second}").click().run()
    assert chat_labels(at, second)  # nothing deleted yet: confirmation shown
    at.button(key=f"cancel-delete-{second}").click().run()
    assert chat_labels(at, second)

    at.button(key=f"delete-{second}").click().run()
    at.button(key=f"confirm-delete-{second}").click().run()
    assert not at.exception, at.exception
    assert chat_labels(at, second) == []                  # gone from the sidebar
    assert at.session_state["thread_id"] != second        # deleting the open chat starts a new one
    assert chat_labels(at, first)                         # other chats untouched


def test_chat_options_are_saved_to_disk(tmp_path):
    from research_agent.chat_meta import ChatMeta

    path = tmp_path / "chats_meta.json"
    meta = ChatMeta(str(path))
    meta.update("t1", pinned=True, title="My chat")
    meta.update("t2", archived=True)
    meta.update("t2", archived=False)  # back to defaults: not stored
    reloaded = ChatMeta(str(path))     # e.g. after restarting the app
    assert reloaded.get("t1") == {"pinned": True, "title": "My chat"}
    assert reloaded.get("t2") == {}
    reloaded.remove("t1")
    assert ChatMeta(str(path)).get("t1") == {}
