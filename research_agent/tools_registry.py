"""Build the full tool list the agent can call.

Standalone tools use the ``@tool`` decorator. Tools that need local
state (the notes file, an HTTP client) are closures wrapped with
``StructuredTool.from_function`` so each agent instance gets its own.
"""

from __future__ import annotations

from pathlib import Path

import httpx
from langchain_core.tools import BaseTool, StructuredTool

from research_agent.calculator import calculator
from research_agent.notes import NotesStore
from research_agent.text_tools import current_datetime, summarise_text, text_statistics
from research_agent.web_tools import (
    WebToolError,
    fetch_url_text,
    format_search_results,
    search_web,
)


def make_tools(
    notes_path: str | Path = "notes.txt",
    http_client: httpx.Client | None = None,
) -> list[BaseTool]:
    notes = NotesStore(notes_path)

    def web_search(query: str, max_results: int = 5) -> str:
        """Search the web for current information and return titles, URLs and snippets."""
        try:
            results = search_web(query, max_results=max_results, client=http_client)
        except WebToolError as exc:
            return f"Search unavailable: {exc}"
        return format_search_results(query, results)

    def fetch_url(url: str, max_chars: int = 6000) -> str:
        """Fetch one http/https page and return its readable text."""
        try:
            return fetch_url_text(url, max_chars=max_chars, client=http_client)
        except WebToolError as exc:
            return f"Fetch unavailable: {exc}"

    def save_note(text: str) -> str:
        """Save a short note to the local notes file for later."""
        return notes.save(text)

    def read_notes(limit: int = 10) -> str:
        """Read back the most recent saved notes."""
        return notes.read(limit=limit)

    def search_notes(keyword: str) -> str:
        """Search saved notes for a keyword."""
        return notes.search(keyword)

    return [
        StructuredTool.from_function(web_search, name="web_search"),
        StructuredTool.from_function(fetch_url, name="fetch_url"),
        calculator,
        text_statistics,
        summarise_text,
        current_datetime,
        StructuredTool.from_function(save_note, name="save_note"),
        StructuredTool.from_function(read_notes, name="read_notes"),
        StructuredTool.from_function(search_notes, name="search_notes"),
    ]


def tool_names(tools: list[BaseTool]) -> list[str]:
    return [tool.name for tool in tools]
