from research_agent.cli import DEMO_QUESTION, main


def run_cli(argv, tmp_path, environ=None, inputs=None):
    output = []
    answers = iter(inputs or [])
    code = main(
        argv,
        input_fn=lambda prompt="": next(answers),
        output_fn=output.append,
        environ={} if environ is None else environ,
    )
    return code, "\n".join(output)


def test_one_shot_mock_calculation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, output = run_cli(["--mock", "Calculate", "18%", "of", "2450"], tmp_path)
    assert code == 0
    assert "441" in output
    assert "Tools used: calculator" in output


def test_demo_question_runs_and_saves_note(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, output = run_cli(["--mock", "--demo"], tmp_path)
    assert code == 0
    assert DEMO_QUESTION in output
    assert "calculator, save_note" in output
    assert "441" in (tmp_path / "notes.txt").read_text(encoding="utf-8")


def test_no_key_and_no_mock_exits_with_guidance(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, output = run_cli(["What is Python?"], tmp_path)
    assert code == 2
    assert "--mock" in output
    assert "GOOGLE_API_KEY" in output


def test_provider_without_key_exits_with_guidance(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, output = run_cli(["--provider", "groq", "hello"], tmp_path)
    assert code == 2
    assert "GROQ_API_KEY" in output


def test_list_tools(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, output = run_cli(["--list-tools"], tmp_path)
    assert code == 0
    for name in ("web_search", "calculator", "save_note"):
        assert name in output


def test_interactive_session_with_memory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, output = run_cli(
        ["--mock", "--interactive"],
        tmp_path,
        inputs=["Calculate 2+2", "What did I ask before?", "quit"],
    )
    assert code == 0
    assert "2+2 = 4" in output
    assert "Earlier you asked: Calculate 2+2" in output


def test_session_file_option(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    session = tmp_path / "session.json"
    code, _ = run_cli(["--mock", "--session", str(session), "Calculate 5+5"], tmp_path)
    assert code == 0
    assert session.exists()
    assert "Calculate 5+5" in session.read_text(encoding="utf-8")


def test_notes_path_option(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    notes = tmp_path / "my-notes.txt"
    code, _ = run_cli(
        ["--mock", "--notes", str(notes), "Save a note: revise chapter four"],
        tmp_path,
    )
    assert code == 0
    assert "revise chapter four" in notes.read_text(encoding="utf-8")
