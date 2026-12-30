"""Mock chat models so the whole agent runs and tests with no API key.

``ScriptedChatModel`` replays a fixed list of replies, which is ideal
for unit tests of the agent loop. ``HeuristicMockChatModel`` looks at
the question and decides on a tool call the way a real model would,
then writes a final answer from the tool result. It proves the tool
calls, state handling and flow; it does not prove real model quality.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr


def _result(message: AIMessage) -> ChatResult:
    return ChatResult(generations=[ChatGeneration(message=message)])


def tool_call_message(name: str, args: dict, call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}],
    )


class ScriptedChatModel(BaseChatModel):
    """Replays scripted AIMessages in order, then answers plainly."""

    responses: list[AIMessage] = []
    _index: int = PrivateAttr(default=0)
    _tools: list = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-mock"

    def bind_tools(self, tools, **kwargs: Any):
        self._tools = list(tools)
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if self._index < len(self.responses):
            message = self.responses[self._index]
            self._index += 1
            return _result(message)
        return _result(AIMessage(content="Scripted replies finished."))


_MATH_HINT = re.compile(r"\d\s*(?:[+\-*/%]|\*\*|//)\s*\(?\s*\d|\d\s*% of\s*\d", re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s)]+")


def extract_expression(question: str) -> str | None:
    """Pull an arithmetic expression out of a plain-English question."""
    text = question.strip().rstrip("?.! ")
    percent = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if percent:
        return f"{percent.group(1)}/100*{percent.group(2)}"
    text = re.sub(
        r"^(please\s+)?(calculate|compute|work out|what is|what's|solve)\s+",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s+and\s+(save|note|remember)\b.*$", "", text, flags=re.IGNORECASE)
    text = text.replace("^", "**").replace("x", "*") if re.fullmatch(r"[\d\s.+\-*/%()^x]+", text) else text
    if re.fullmatch(r"[\d\s.+\-*/%()]+", text) and any(ch.isdigit() for ch in text):
        return text.strip()
    match = re.search(r"\(?[\d.]+(?:\s*[+\-*/%]\s*\(?[\d.]+\)?)+", text)
    return match.group(0).strip() if match else None


class HeuristicMockChatModel(BaseChatModel):
    """A deterministic stand-in model that routes questions to tools."""

    _counter: int = PrivateAttr(default=0)
    _tools: list = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "heuristic-mock"

    def bind_tools(self, tools, **kwargs: Any):
        self._tools = list(tools)
        return self

    def _call(self, name: str, args: dict) -> ChatResult:
        self._counter += 1
        return _result(tool_call_message(name, args, f"mock_call_{self._counter}"))

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        humans = [m for m in messages if isinstance(m, HumanMessage)]
        question = str(humans[-1].content) if humans else ""
        lowered = question.lower()
        last = messages[-1] if messages else None

        if isinstance(last, ToolMessage):
            tool_text = str(last.content)
            wants_save = bool(re.search(r"\band\s+(save|note|remember)\b", lowered))
            already_saved = any(
                isinstance(m, ToolMessage) and m.name == "save_note" for m in messages
            )
            if wants_save and not already_saved and last.name != "save_note":
                first_line = tool_text.strip().splitlines()[0] if tool_text.strip() else tool_text
                return self._call("save_note", {"text": f"From question {question!r}: {first_line}"})
            return _result(AIMessage(content=self._final_answer(question, tool_text)))

        if re.search(r"what did i ask|previous question|earlier question", lowered):
            earlier = [str(m.content) for m in humans[:-1]]
            if earlier:
                reply = "Earlier you asked: " + "; ".join(earlier)
            else:
                reply = "This is the first question in this session."
            return _result(AIMessage(content=reply))

        save_match = re.search(
            r"(?:save a note|save note|remember|note)\s*:\s*(.+)", question, re.IGNORECASE | re.DOTALL
        )
        if save_match:
            return self._call("save_note", {"text": save_match.group(1).strip()})
        search_notes = re.search(r"search (?:my )?notes for\s+(.+)", lowered)
        if search_notes:
            return self._call("search_notes", {"keyword": search_notes.group(1).strip(" ?.\"'")})
        if re.search(r"read (?:my )?notes|show (?:my )?notes|my notes", lowered):
            return self._call("read_notes", {"limit": 10})
        if re.search(r"\b(today|date|time now|current time|what day)\b", lowered):
            zone = "Asia/Karachi" if "karachi" in lowered or "pakistan" in lowered else "UTC"
            return self._call("current_datetime", {"timezone_name": zone})
        summarise_match = re.search(
            r"(?:summarise|summarize|summary of)\s*:\s*(.+)", question, re.IGNORECASE | re.DOTALL
        )
        if summarise_match:
            return self._call("summarise_text", {"text": summarise_match.group(1).strip()})
        stats_match = re.search(
            r"(?:text stats|word count|statistics)\s*:\s*(.+)", question, re.IGNORECASE | re.DOTALL
        )
        if stats_match:
            return self._call("text_statistics", {"text": stats_match.group(1).strip()})
        url_match = _URL_RE.search(question)
        if url_match and re.search(r"fetch|read|open|summar", lowered):
            return self._call("fetch_url", {"url": url_match.group(0)})
        expression = extract_expression(question)
        if expression and (
            _MATH_HINT.search(question)
            or re.search(r"calculate|compute|work out", lowered)
        ):
            return self._call("calculator", {"expression": expression})
        if re.search(r"^(hi|hello|hey|salam|assalam)\b", lowered):
            return _result(
                AIMessage(
                    content=(
                        "Hello. I am a research agent running on a mock model. "
                        "Ask me to search the web, calculate something, save a note, "
                        "or summarise text. Use a free API key for real model answers."
                    )
                )
            )
        # Default research behaviour: search the web for the question.
        query = re.sub(
            r"^(please\s+)?(search|research|look up|find|google)\s+(for\s+)?",
            "",
            question.strip(),
            flags=re.IGNORECASE,
        )
        query = re.sub(r"\s+and\s+(save|note|remember)\b.*$", "", query, flags=re.IGNORECASE)
        return self._call("web_search", {"query": query.strip(" ?.\"'") or question})

    @staticmethod
    def _final_answer(question: str, tool_text: str) -> str:
        body = tool_text.strip()
        if body.startswith("Web results for"):
            return (
                "Here is what the web search found. The sources are listed "
                "below the answer.\n\n" + body
            )
        if "unavailable" in body.lower() or "error" in body.lower():
            return f"I tried a tool but it could not complete: {body}"
        return body
