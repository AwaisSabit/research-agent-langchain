from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from research_agent.mock_model import (
    HeuristicMockChatModel,
    ScriptedChatModel,
    extract_expression,
    tool_call_message,
)


def ask_model(model, question):
    return model.invoke([HumanMessage(content=question)])


def test_scripted_model_replays_in_order():
    model = ScriptedChatModel(responses=[AIMessage(content="first"), AIMessage(content="second")])
    assert model.invoke("hi").content == "first"
    assert model.invoke("hi").content == "second"
    assert "finished" in model.invoke("hi").content


def test_scripted_model_can_emit_tool_calls():
    model = ScriptedChatModel(responses=[tool_call_message("calculator", {"expression": "2+2"}, "c1")])
    reply = model.invoke("add")
    assert reply.tool_calls[0]["name"] == "calculator"
    assert reply.tool_calls[0]["args"] == {"expression": "2+2"}


def test_extract_expression_percent_of():
    assert extract_expression("Calculate 18% of 2450") == "18/100*2450"


def test_extract_expression_plain():
    assert extract_expression("What is 12 * 8?") == "12 * 8"


def test_extract_expression_none_for_words():
    assert extract_expression("Tell me about Lahore") is None


def test_heuristic_routes_math_to_calculator():
    reply = ask_model(HeuristicMockChatModel(), "Calculate 15% of 800")
    assert reply.tool_calls[0]["name"] == "calculator"
    assert reply.tool_calls[0]["args"]["expression"] == "15/100*800"


def test_heuristic_routes_research_to_search():
    reply = ask_model(HeuristicMockChatModel(), "Research the history of the printing press")
    assert reply.tool_calls[0]["name"] == "web_search"
    assert "printing press" in reply.tool_calls[0]["args"]["query"]


def test_heuristic_routes_date_question():
    reply = ask_model(HeuristicMockChatModel(), "What is today's date in Karachi?")
    assert reply.tool_calls[0]["name"] == "current_datetime"
    assert reply.tool_calls[0]["args"]["timezone_name"] == "Asia/Karachi"


def test_heuristic_routes_save_note():
    reply = ask_model(HeuristicMockChatModel(), "Save a note: bring markers tomorrow")
    assert reply.tool_calls[0]["name"] == "save_note"
    assert reply.tool_calls[0]["args"]["text"] == "bring markers tomorrow"


def test_heuristic_routes_read_and_search_notes():
    model = HeuristicMockChatModel()
    assert ask_model(model, "Show my notes").tool_calls[0]["name"] == "read_notes"
    reply = ask_model(model, "Search my notes for markers")
    assert reply.tool_calls[0]["name"] == "search_notes"
    assert reply.tool_calls[0]["args"]["keyword"] == "markers"


def test_heuristic_routes_summarise_and_stats():
    model = HeuristicMockChatModel()
    reply = ask_model(model, "Summarise: Cats sleep all day. Dogs bark at night.")
    assert reply.tool_calls[0]["name"] == "summarise_text"
    reply = ask_model(model, "Word count: one two three")
    assert reply.tool_calls[0]["name"] == "text_statistics"


def test_heuristic_routes_fetch_url():
    reply = ask_model(HeuristicMockChatModel(), "Fetch https://example.com/page please")
    assert reply.tool_calls[0]["name"] == "fetch_url"
    assert reply.tool_calls[0]["args"]["url"] == "https://example.com/page"


def test_heuristic_greeting_answers_directly():
    reply = ask_model(HeuristicMockChatModel(), "Hello there")
    assert reply.tool_calls == []
    assert "mock model" in reply.content


def test_heuristic_final_answer_uses_tool_result():
    model = HeuristicMockChatModel()
    messages = [
        HumanMessage(content="Calculate 2+2"),
        tool_call_message("calculator", {"expression": "2+2"}, "c1"),
        ToolMessage(content="2+2 = 4", tool_call_id="c1", name="calculator"),
    ]
    reply = model.invoke(messages)
    assert reply.content == "2+2 = 4"


def test_heuristic_saves_note_after_tool_when_asked():
    model = HeuristicMockChatModel()
    messages = [
        HumanMessage(content="Calculate 2+2 and save a note about it"),
        tool_call_message("calculator", {"expression": "2+2"}, "c1"),
        ToolMessage(content="2+2 = 4", tool_call_id="c1", name="calculator"),
    ]
    reply = model.invoke(messages)
    assert reply.tool_calls[0]["name"] == "save_note"
    assert "2+2 = 4" in reply.tool_calls[0]["args"]["text"]


def test_heuristic_remembers_earlier_question():
    model = HeuristicMockChatModel()
    messages = [
        HumanMessage(content="Calculate 2+2"),
        AIMessage(content="2+2 = 4"),
        HumanMessage(content="What did I ask before?"),
    ]
    reply = model.invoke(messages)
    assert "Calculate 2+2" in reply.content
