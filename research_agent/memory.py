"""Conversation memory: in-session history plus an optional JSON file.

Only plain human/assistant turns are persisted. Tool calls stay in the
live message list for the current run, which keeps the session file
small and readable.
"""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


class ConversationMemory:
    def __init__(self, session_path: str | Path | None = None):
        self.session_path = Path(session_path) if session_path else None
        self.turns: list[dict] = []
        if self.session_path and self.session_path.exists():
            self._load()

    def _load(self) -> None:
        try:
            data = json.loads(self.session_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.turns = []
            return
        if isinstance(data, list):
            self.turns = [
                {"role": str(item.get("role", "")), "content": str(item.get("content", ""))}
                for item in data
                if isinstance(item, dict) and item.get("role") in ("human", "ai")
            ]

    def as_messages(self) -> list[BaseMessage]:
        messages: list[BaseMessage] = []
        for turn in self.turns:
            if turn["role"] == "human":
                messages.append(HumanMessage(content=turn["content"]))
            else:
                messages.append(AIMessage(content=turn["content"]))
        return messages

    def record(self, question: str, answer: str) -> None:
        self.turns.append({"role": "human", "content": question})
        self.turns.append({"role": "ai", "content": answer})
        self.save()

    def save(self) -> None:
        if not self.session_path:
            return
        self.session_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_path.write_text(
            json.dumps(self.turns, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def clear(self) -> None:
        self.turns = []
        self.save()
