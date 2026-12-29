"""Regression tests for issue #86: `.env.example` placeholder API keys.

CONTRIBUTING.md tells developers to `cp .env.example .env`. That file ships
values such as `your_gemini_api_key_here`, which used to load as real keys.
That broke `test_default_config_has_no_api_key_required` and let the provider
factories' `if not <KEY>:` guards pass with a key that can never work.
"""

import importlib
import io
import re
from pathlib import Path

import pytest
from dotenv import dotenv_values

import config.settings as settings_module
from config.settings import _api_key_from_env

API_KEY_NAMES = (
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "NVIDIA_NIM_API_KEY",
    "GROQ_API_KEY",
    "AZURE_SPEECH_KEY",
)

ENV_EXAMPLE = Path(__file__).resolve().parent.parent / ".env.example"


class TestApiKeyFromEnv:
    @pytest.mark.parametrize(
        "placeholder",
        [
            "your_gemini_api_key_here",
            "your_gemini_api_key",  # README.md demo snippet, no `_here`
            "your_azure_speech_key_here",
            "your_openai_api_key_here",
            "YOUR_GROQ_API_KEY_HERE",
            "  your_nvidia_api_key_here  ",
        ],
    )
    def test_placeholder_is_treated_as_unset(self, monkeypatch, placeholder):
        monkeypatch.setenv("GEMINI_API_KEY", placeholder)
        assert _api_key_from_env("GEMINI_API_KEY") == ""

    @pytest.mark.parametrize("value", ["", "   "])
    def test_blank_is_treated_as_unset(self, monkeypatch, value):
        monkeypatch.setenv("GEMINI_API_KEY", value)
        assert _api_key_from_env("GEMINI_API_KEY") == ""

    def test_missing_is_treated_as_unset(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        assert _api_key_from_env("GEMINI_API_KEY") == ""

    @pytest.mark.parametrize(
        "real_key",
        [
            "AIzaSyD-realLookingKey_123",
            "sk-proj-abc123",
            "gsk_your_key_lookalike",  # contains "your_" but is not a placeholder
            "your_team_shared_token",  # starts with "your_" but is not a "..._key"
        ],
    )
    def test_real_key_is_preserved(self, monkeypatch, real_key):
        monkeypatch.setenv("GEMINI_API_KEY", real_key)
        assert _api_key_from_env("GEMINI_API_KEY") == real_key


def _env_example_values():
    """Parse .env.example the way `load_dotenv()` would (quotes, inline
    comments). Commented-out `# KEY=value` lines are uncommented first so the
    optional keys (e.g. AZURE_SPEECH_KEY) are checked too."""
    text = ENV_EXAMPLE.read_text(encoding="utf-8")
    uncommented = re.sub(r"(?m)^#\s*(?=[A-Z0-9_]+=)", "", text)
    return dotenv_values(stream=io.StringIO(uncommented))


class TestEnvExamplePlaceholders:
    def test_every_api_key_placeholder_in_env_example_resolves_to_unset(
        self, monkeypatch
    ):
        """Guards against a future `.env.example` placeholder that does not
        follow the `your_..._here` pattern and would slip through again."""
        values = _env_example_values()
        for name in API_KEY_NAMES:
            assert name in values, f"{name} is missing from .env.example"
            monkeypatch.setenv(name, values[name])
            assert (
                _api_key_from_env(name) == ""
            ), f".env.example value for {name} ({values[name]!r}) would load as a real key"

    def test_settings_module_loads_env_example_keys_as_unset(self, monkeypatch):
        """End to end: with the env populated exactly as `cp .env.example .env`
        would populate it, config.settings exposes empty keys."""
        values = _env_example_values()
        for name in API_KEY_NAMES:
            monkeypatch.setenv(name, values[name])
        try:
            importlib.reload(settings_module)
            for name in API_KEY_NAMES:
                assert getattr(settings_module, name) == "", name
        finally:
            monkeypatch.undo()
            importlib.reload(settings_module)


class TestProviderFactoryWithPlaceholderKey:
    @pytest.mark.parametrize(
        "provider, key_name",
        [
            ("gemini", "GEMINI_API_KEY"),
            ("openai", "OPENAI_API_KEY"),
            ("groq", "GROQ_API_KEY"),
            ("nvidia_nim", "NVIDIA_NIM_API_KEY"),
        ],
    )
    def test_placeholder_key_raises_clear_missing_key_error(
        self, monkeypatch, provider, key_name
    ):
        from providers.llm import get_llm_provider

        monkeypatch.setenv(key_name, f"your_{provider}_api_key_here")
        monkeypatch.setattr(f"providers.llm.{key_name}", _api_key_from_env(key_name))
        monkeypatch.setattr("providers.llm.LLM_PROVIDER", provider)

        with pytest.raises(ValueError, match=key_name):
            get_llm_provider()
