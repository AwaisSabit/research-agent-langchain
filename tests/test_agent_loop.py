import httpx
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from research_agent.agent import ResearchAgent, extract_sources, format_result
from research_agent.memory import ConversationMemory
from research_agent.mock_model import HeuristicMockChatModel, ScriptedChatModel, tool_call_message
from research_agent.tools_registry import make_tools, tool_names

SEARCH_HTML = """
<a class="result__a" href="https://example.com/facts">Facts</a>
<a class="result__snippet" href="#">Some facts.</a>
"""


def make_agent(tmp_path, model=None, **kwargs):
    return ResearchAgent(
        model or HeuristicMockChatModel(),
        make_tools(tmp_path / "notes.txt"),
        **kwargs,
    )


def test_tool_call_round_trip(tmp_path):
    agent = make_agent(tmp_path)
    result = agent.ask("Calculate 18% of 2450")
    assert "441" in result.answer
    assert [call["name"] for call in result.tool_calls] == ["calculator"]
    assert result.steps == 2


def test_multi_step_calculate_then_save(tmp_path):
    agent = make_agent(tmp_path)
    result = agent.ask("Calculate 18% of 2450 and save a note about the result")
    assert [call["name"] for call in result.tool_calls] == ["calculator", "save_note"]
    assert "441" in (tmp_path / "notes.txt").read_text(encoding="utf-8")


def test_direct_answer_without_tools(tmp_path):
    agent = make_agent(tmp_path)
    result = agent.ask("Hello")
    assert result.tool_calls == []
    assert result.steps == 1


def test_empty_question(tmp_path):
    result = make_agent(tmp_path).ask("   ")
    assert "ask a question" in result.answer.lower()


def test_max_steps_guard(tmp_path):
    looping = ScriptedChatModel(
        responses=[tool_call_message("calculator", {"expression": "1+1"}, f"c{i}") for i in range(10)]
    )
    agent = make_agent(tmp_path, model=looping, max_steps=3)
    result = agent.ask("keep calculating")
    assert result.stopped_early is True
    assert result.steps == 3
    assert "Stopped after 3 steps" in result.answer


def test_unknown_tool_is_reported_not_raised(tmp_path):
    model = ScriptedChatModel(
        responses=[
            tool_call_message("teleport", {}, "c1"),
            AIMessage(content="That tool does not exist."),
        ]
    )
    result = make_agent(tmp_path, model=model).ask("teleport me")
    assert result.answer == "That tool does not exist."
    tool_messages = [m for m in make_agent(tmp_path).messages]
    assert tool_messages  # sanity: agent built fine


def test_broken_tool_does_not_kill_loop(tmp_path):
    @tool
    def exploding_tool(value: str) -> str:
        """A tool that always fails."""
        raise RuntimeError("boom")

    model = ScriptedChatModel(
        responses=[
            tool_call_message("exploding_tool", {"value": "x"}, "c1"),
            AIMessage(content="The tool failed, sorry."),
        ]
    )
    agent = ResearchAgent(model, [exploding_tool])
    result = agent.ask("try it")
    assert result.answer == "The tool failed, sorry."


def test_sources_collected_from_search(tmp_path):
    def handler(request):
        return httpx.Response(200, text=SEARCH_HTML)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    agent = ResearchAgent(
        HeuristicMockChatModel(),
        make_tools(tmp_path / "notes.txt", http_client=client),
    )
    result = agent.ask("Research example facts")
    assert result.sources == ["https://example.com/facts"]
    formatted = format_result(result)
    assert "Sources:" in formatted
    assert "[1] https://example.com/facts" in formatted
    assert "Tools used: web_search" in formatted


def test_extract_sources_dedupes_and_trims():
    text = "See https://a.example/x, and https://a.example/x again plus https://b.example/y."
    assert extract_sources(text) == ["https://a.example/x", "https://b.example/y"]


def test_memory_across_turns(tmp_path):
    agent = make_agent(tmp_path)
    agent.ask("Calculate 2+2")
    result = agent.ask("What did I ask before?")
    assert "Calculate 2+2" in result.answer


def test_session_file_persists_turns(tmp_path):
    session = tmp_path / "session.json"
    agent = ResearchAgent(
        HeuristicMockChatModel(),
        make_tools(tmp_path / "notes.txt"),
        memory=ConversationMemory(session),
    )
    agent.ask("Calculate 3+4")
    reloaded = ConversationMemory(session)
    assert len(reloaded.turns) == 2
    assert reloaded.turns[0]["content"] == "Calculate 3+4"
    assert "7" in reloaded.turns[1]["content"]


def test_corrupt_session_file_starts_fresh(tmp_path):
    session = tmp_path / "session.json"
    session.write_text("not json at all", encoding="utf-8")
    memory = ConversationMemory(session)
    assert memory.turns == []


def test_registry_has_all_tools(tmp_path):
    names = tool_names(make_tools(tmp_path / "notes.txt"))
    assert names == [
        "web_search",
        "fetch_url",
        "calculator",
        "text_statistics",
        "summarise_text",
        "current_datetime",
        "save_note",
        "read_notes",
        "search_notes",
    ]
