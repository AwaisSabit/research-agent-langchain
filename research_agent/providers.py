"""Choose and build a real chat model from free-tier provider keys.

Keys are read from environment variables only. Provider packages are
imported lazily, so the mock path and the test suite need none of them.
"""

from __future__ import annotations

import os
from pathlib import Path

PROVIDERS = {
    "google": {
        "env_key": "GOOGLE_API_KEY",
        "model_env": "GOOGLE_MODEL",
        "default_model": "gemini-2.0-flash",
        "package": "langchain-google-genai",
        "signup": "https://aistudio.google.com/apikey",
        "label": "Google Gemini (free tier)",
    },
    "groq": {
        "env_key": "GROQ_API_KEY",
        "model_env": "GROQ_MODEL",
        "default_model": "llama-3.3-70b-versatile",
        "package": "langchain-groq",
        "signup": "https://console.groq.com/keys",
        "label": "Groq (free tier)",
    },
    "openrouter": {
        "env_key": "OPENROUTER_API_KEY",
        "model_env": "OPENROUTER_MODEL",
        "default_model": "meta-llama/llama-3.3-70b-instruct:free",
        "package": "langchain-openai",
        "signup": "https://openrouter.ai/keys",
        "label": "OpenRouter (free models)",
    },
}

# Order matters: the first provider with a key present wins.
PROVIDER_ORDER = ["google", "groq", "openrouter"]


class ProviderError(RuntimeError):
    """Raised when no usable provider key/package combination exists."""


def load_env_file(path: str | Path = ".env", environ=None) -> dict:
    """Read simple KEY=value lines into a dict without overriding real env vars.

    This is a tiny convenience loader, not a full dotenv implementation.
    Values are never printed anywhere.
    """
    env = dict(os.environ if environ is None else environ)
    env_path = Path(path)
    if not env_path.exists():
        return env
    for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in env:
            env[key] = value
    return env


def available_providers(environ=None) -> list[str]:
    env = os.environ if environ is None else environ
    return [name for name in PROVIDER_ORDER if (env.get(PROVIDERS[name]["env_key"]) or "").strip()]


def select_provider(environ=None, preferred: str | None = None) -> str | None:
    """Pick a provider name, or return None when no free key is present."""
    env = os.environ if environ is None else environ
    if preferred:
        name = preferred.strip().lower()
        if name not in PROVIDERS:
            raise ProviderError(
                f"Unknown provider {preferred!r}. Choose one of: {', '.join(PROVIDER_ORDER)}."
            )
        if not (env.get(PROVIDERS[name]["env_key"]) or "").strip():
            info = PROVIDERS[name]
            raise ProviderError(
                f"{info['env_key']} is not set, so {info['label']} cannot be used. "
                f"Get a free key at {info['signup']} or run with --mock."
            )
        return name
    found = available_providers(env)
    return found[0] if found else None


def no_key_message() -> str:
    lines = ["No free API key found. Either run with --mock (no key needed), or set one of:"]
    for name in PROVIDER_ORDER:
        info = PROVIDERS[name]
        lines.append(f"  {info['env_key']}  ({info['label']}: {info['signup']})")
    return "\n".join(lines)


def build_chat_model(provider: str, environ=None):
    """Import the provider package lazily and build its chat model."""
    env = os.environ if environ is None else environ
    if provider not in PROVIDERS:
        raise ProviderError(f"Unknown provider {provider!r}.")
    info = PROVIDERS[provider]
    api_key = (env.get(info["env_key"]) or "").strip()
    if not api_key:
        raise ProviderError(
            f"{info['env_key']} is not set. Get a free key at {info['signup']} or run with --mock."
        )
    model_name = (env.get(info["model_env"]) or "").strip() or info["default_model"]
    try:
        if provider == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key, temperature=0)
        if provider == "groq":
            from langchain_groq import ChatGroq

            return ChatGroq(model=model_name, api_key=api_key, temperature=0)
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=0,
        )
    except ImportError:
        raise ProviderError(
            f"The {info['package']} package is not installed. "
            f"Install it with: pip install {info['package']}"
        ) from None
