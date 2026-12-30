"""The agent loop: model decides, tools run, results go back to the model."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from research_agent.memory import ConversationMemory

SYSTEM_PROMPT = (
    "You are a careful research assistant. Use the tools when they help: "
    "search the web for current facts, use the calculator for arithmetic, "
    "fetch a page before quoting it, and save notes only when asked. "
    "Cite the sources you used and say plainly when a tool fails or a "
    "fact could not be verified."
)

_URL_RE = re.compile(r"https?://[^\s)\]\"']+")


@dataclass
class AgentResult:
    question: str
    answer: str
    tool_calls: list[dict] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    steps: int = 0
    stopped_early: bool = False


def extract_sources(text: str) -> list[str]:
    """Collect unique URLs from tool output, in first-seen order."""
    seen: list[str] = []
    for url in _URL_RE.findall(text or ""):
        cleaned = url.rstrip(".,;")
        if cleaned not in seen:
            seen.append(cleaned)
    return seen


class ResearchAgent:
    def __init__(
        self,
        model,
        tools: list[BaseTool],
        max_steps: int = 6,
        memory: ConversationMemory | None = None,
        system_prompt: str = SYSTEM_PROMPT,
    ):
        self.model = model
        self.tools = {tool.name: tool for tool in tools}
        self.max_steps = max(1, int(max_steps))
        self.memory = memory or ConversationMemory()
        self.system_prompt = system_prompt
        self.messages: list[BaseMessage] = [SystemMessage(content=system_prompt)]
        self.messages.extend(self.memory.as_messages())

    def _run_tool(self, call: dict) -> ToolMessage:
        name = call.get("name", "")
        args = call.get("args") or {}
        tool = self.tools.get(name)
        if tool is None:
            content = f"Unknown tool {name!r}. Available tools: {', '.join(sorted(self.tools))}."
        else:
            try:
                content = str(tool.invoke(args))
            except Exception as exc:  # a broken tool must not kill the loop
                content = f"Tool {name} failed: {exc}"
        return ToolMessage(content=content, tool_call_id=call.get("id") or name, name=name)

    def ask(self, question: str) -> AgentResult:
        cleaned = (question or "").strip()
        if not cleaned:
            return AgentResult(question=question, answer="Please ask a question.")
        self.messages.append(HumanMessage(content=cleaned))
        result = AgentResult(question=cleaned, answer="")
        bound_model = self.model.bind_tools(list(self.tools.values()))

        for step in range(1, self.max_steps + 1):
            result.steps = step
            reply = bound_model.invoke(self.messages)
            if not isinstance(reply, AIMessage):
                reply = AIMessage(content=str(getattr(reply, "content", reply)))
            self.messages.append(reply)
            calls = list(getattr(reply, "tool_calls", None) or [])
            if not calls:
                result.answer = str(reply.content).strip()
                break
            for call in calls:
                result.tool_calls.append(
                    {"name": call.get("name", ""), "args": call.get("args") or {}}
                )
                tool_message = self._run_tool(call)
                self.messages.append(tool_message)
                for source in extract_sources(str(tool_message.content)):
                    if source not in result.sources:
                        result.sources.append(source)
        else:
            result.stopped_early = True
            result.answer = (
                f"Stopped after {self.max_steps} steps without a final answer. "
                "Try a narrower question or raise --max-steps."
            )
            self.messages.append(AIMessage(content=result.answer))

        self.memory.record(cleaned, result.answer)
        return result


def format_result(result: AgentResult) -> str:
    """Render a structured final answer with tools used and sources."""
    lines = [result.answer or "(no answer)"]
    if result.tool_calls:
        lines.append("")
        lines.append("Tools used: " + ", ".join(call["name"] for call in result.tool_calls))
    if result.sources:
        lines.append("")
        lines.append("Sources:")
        for index, source in enumerate(result.sources, start=1):
            lines.append(f"  [{index}] {source}")
    return "\n".join(lines)
