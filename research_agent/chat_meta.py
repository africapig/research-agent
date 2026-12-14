"""Per-chat settings for the web UI: pinned, archived and a custom name.

Kept separate from the agent's memory (the checkpointer) because these are UI
preferences, not part of the conversation. Stored in memory, or in a small
JSON file when the UI's "Save chats to disk" option is on.
"""
from __future__ import annotations

import json
from pathlib import Path


class ChatMeta:
    def __init__(self, path: str | None = None):
        self.path = Path(path) if path else None
        self.data: dict[str, dict] = {}
        if self.path and self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self.data = {}  # a broken file shouldn't stop the app

    def get(self, thread_id: str) -> dict:
        return self.data.get(thread_id, {})

    def update(self, thread_id: str, **fields) -> None:
        entry = self.data.setdefault(thread_id, {})
        for key, value in fields.items():
            if value in (None, False, ""):
                entry.pop(key, None)  # keep the file small: only store what's set
            else:
                entry[key] = value
        if not entry:
            self.data.pop(thread_id, None)
        self._save()

    def remove(self, thread_id: str) -> None:
        if self.data.pop(thread_id, None) is not None:
            self._save()

    def _save(self) -> None:
        if self.path:
            self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
