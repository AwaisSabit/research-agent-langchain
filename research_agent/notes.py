"""A tiny local notes file the agent can write to and read back."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

_ENTRY_PREFIX = "## "


class NotesStore:
    """Append-only notes kept in one plain-text file.

    Each note is a heading line with a timestamp followed by the note
    text, so the file stays readable in any editor.
    """

    def __init__(self, path: str | Path = "notes.txt", clock=None):
        self.path = Path(path)
        self._clock = clock or datetime.now

    def save(self, text: str) -> str:
        cleaned = (text or "").strip()
        if not cleaned:
            return "Nothing to save: the note was empty."
        stamp = self._clock().strftime("%Y-%m-%d %H:%M:%S")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(f"{_ENTRY_PREFIX}{stamp}\n{cleaned}\n\n")
        return f"Saved note at {stamp}: {cleaned}"

    def entries(self) -> list[str]:
        if not self.path.exists():
            return []
        raw = self.path.read_text(encoding="utf-8", errors="replace")
        chunks = [chunk.strip() for chunk in raw.split(_ENTRY_PREFIX) if chunk.strip()]
        return chunks

    def read(self, limit: int = 10) -> str:
        entries = self.entries()
        if not entries:
            return "No notes saved yet."
        shown = entries[-max(1, int(limit)):]
        body = "\n\n".join(f"{_ENTRY_PREFIX}{entry}" for entry in shown)
        return f"{len(shown)} of {len(entries)} note(s):\n{body}"

    def search(self, keyword: str) -> str:
        needle = (keyword or "").strip().lower()
        if not needle:
            return "Give a keyword to search the notes for."
        matches = [entry for entry in self.entries() if needle in entry.lower()]
        if not matches:
            return f"No notes mention {keyword!r}."
        body = "\n\n".join(f"{_ENTRY_PREFIX}{entry}" for entry in matches)
        return f"{len(matches)} matching note(s):\n{body}"
