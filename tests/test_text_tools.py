from research_agent.text_tools import (
    current_datetime,
    split_sentences,
    summarise,
    summarise_text,
    text_stats,
    text_statistics,
)

LONG_TEXT = (
    "Cats sleep for long hours every day. "
    "Dogs need daily walks and training. "
    "Cats groom themselves carefully after meals. "
    "Birds sing early in the morning. "
    "Cats hunt small toys around the house. "
    "Fish swim quietly in clean water."
)


def test_split_sentences():
    assert split_sentences("One. Two? Three!") == ["One.", "Two?", "Three!"]
    assert split_sentences("") == []


def test_text_stats_counts():
    stats = text_stats("Hello brave new world. Python is fun!")
    assert stats["words"] == 7
    assert stats["sentences"] == 2
    assert stats["characters"] == len("Hello brave new world. Python is fun!")


def test_text_stats_empty():
    stats = text_stats("")
    assert stats["words"] == 0
    assert stats["reading_time_minutes"] == 0.0


def test_summarise_short_text_unchanged():
    assert summarise("Only one sentence here.") == "Only one sentence here."


def test_summarise_picks_key_sentences_in_order():
    summary = summarise(LONG_TEXT, max_sentences=2)
    assert summary.count(".") == 2
    assert "Cats" in summary


def test_summarise_empty():
    assert summarise("") == ""


def test_text_statistics_tool_output():
    output = text_statistics.invoke({"text": "One two three."})
    assert "Words: 3" in output


def test_summarise_text_tool_output():
    output = summarise_text.invoke({"text": LONG_TEXT, "max_sentences": 2})
    assert output
    assert len(output) < len(LONG_TEXT)


def test_current_datetime_utc():
    output = current_datetime.invoke({"timezone_name": "UTC"})
    assert "UTC" in output


def test_current_datetime_named_zone():
    output = current_datetime.invoke({"timezone_name": "Asia/Karachi"})
    assert "Asia/Karachi" in output


def test_current_datetime_bad_zone_falls_back():
    output = current_datetime.invoke({"timezone_name": "Nowhere/Special"})
    assert "not recognised" in output
