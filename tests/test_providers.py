import pytest

from research_agent.providers import (
    ProviderError,
    available_providers,
    build_chat_model,
    load_env_file,
    no_key_message,
    select_provider,
)


def test_no_keys_means_no_provider():
    assert select_provider({}) is None
    assert available_providers({}) == []


def test_blank_keys_do_not_count():
    assert select_provider({"GOOGLE_API_KEY": "   "}) is None


def test_google_wins_when_several_keys_present():
    env = {"GROQ_API_KEY": "g", "GOOGLE_API_KEY": "k", "OPENROUTER_API_KEY": "o"}
    assert select_provider(env) == "google"
    assert available_providers(env) == ["google", "groq", "openrouter"]


def test_groq_then_openrouter_order():
    assert select_provider({"OPENROUTER_API_KEY": "o", "GROQ_API_KEY": "g"}) == "groq"
    assert select_provider({"OPENROUTER_API_KEY": "o"}) == "openrouter"


def test_preferred_provider_with_key():
    env = {"GOOGLE_API_KEY": "k", "GROQ_API_KEY": "g"}
    assert select_provider(env, preferred="groq") == "groq"


def test_preferred_provider_without_key_explains():
    with pytest.raises(ProviderError, match="GROQ_API_KEY is not set"):
        select_provider({"GOOGLE_API_KEY": "k"}, preferred="groq")


def test_unknown_provider_rejected():
    with pytest.raises(ProviderError, match="Unknown provider"):
        select_provider({}, preferred="made-up")


def test_build_model_without_key_explains_free_signup():
    with pytest.raises(ProviderError, match="aistudio.google.com"):
        build_chat_model("google", environ={})


def test_build_model_missing_package_gives_install_hint(monkeypatch):
    # Provider packages are not installed in the test environment, so the
    # lazy import must fail with a clear pip hint instead of a traceback.
    import importlib.util

    if importlib.util.find_spec("langchain_groq") is not None:
        pytest.skip("langchain-groq is installed here")
    with pytest.raises(ProviderError, match="pip install langchain-groq"):
        build_chat_model("groq", environ={"GROQ_API_KEY": "test-key"})


def test_no_key_message_lists_all_free_options():
    message = no_key_message()
    for name in ("GOOGLE_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "--mock"):
        assert name in message


def test_load_env_file_reads_values_without_overriding(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nGOOGLE_API_KEY=from-file\nEMPTY=\nBROKEN LINE\n", encoding="utf-8")
    env = load_env_file(env_file, environ={"GROQ_API_KEY": "real"})
    assert env["GOOGLE_API_KEY"] == "from-file"
    assert env["GROQ_API_KEY"] == "real"


def test_load_env_file_missing_file_is_fine(tmp_path):
    assert load_env_file(tmp_path / "nope.env", environ={"A": "1"}) == {"A": "1"}
