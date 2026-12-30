from datetime import datetime

from research_agent.notes import NotesStore


def make_store(tmp_path):
    return NotesStore(tmp_path / "notes.txt", clock=lambda: datetime(2026, 12, 30, 12, 0, 0))


def test_save_and_read_round_trip(tmp_path):
    store = make_store(tmp_path)
    message = store.save("Buy notebooks for the class")
    assert "Saved note" in message
    assert "Buy notebooks" in store.read()


def test_read_empty_store(tmp_path):
    assert make_store(tmp_path).read() == "No notes saved yet."


def test_save_empty_note_is_refused(tmp_path):
    store = make_store(tmp_path)
    assert "Nothing to save" in store.save("   ")
    assert store.entries() == []


def test_entries_keep_order_and_limit(tmp_path):
    store = make_store(tmp_path)
    for index in range(5):
        store.save(f"note number {index}")
    assert len(store.entries()) == 5
    limited = store.read(limit=2)
    assert "note number 4" in limited
    assert "note number 0" not in limited


def test_search_notes(tmp_path):
    store = make_store(tmp_path)
    store.save("Lahore weather is cold in December")
    store.save("Karachi weather is mild in December")
    result = store.search("lahore")
    assert "1 matching" in result
    assert "Lahore" in result


def test_search_notes_no_match(tmp_path):
    store = make_store(tmp_path)
    store.save("Something else entirely")
    assert "No notes mention" in store.search("zebra")


def test_notes_file_is_created_in_new_folder(tmp_path):
    store = NotesStore(tmp_path / "deep" / "folder" / "notes.txt")
    store.save("nested note")
    assert (tmp_path / "deep" / "folder" / "notes.txt").exists()
