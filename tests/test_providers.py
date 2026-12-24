import pytest

from app.config import Settings
from app.providers.base import ProviderNotConfiguredError, ProviderUnsupportedCapabilityError
from app.providers.registry import ProviderRegistry


def test_only_gemini_enabled_when_only_gemini_key_set() -> None:
    settings = Settings(_env_file=None, GEMINI_API_KEY="test-gemini-placeholder-key")
    registry = ProviderRegistry(settings)
    statuses = {item.provider_key: item for item in registry.list_statuses()}

    assert statuses["gemini"].enabled is True
    assert statuses["openai"].enabled is False
    assert statuses["claude"].enabled is False
    assert statuses["deepseek"].enabled is False


def test_unconfigured_provider_raises_without_silent_fallback() -> None:
    settings = Settings(_env_file=None, GEMINI_API_KEY="test-gemini-placeholder-key", OPENAI_API_KEY="", ANTHROPIC_API_KEY="")
    registry = ProviderRegistry(settings)

    with pytest.raises(ProviderNotConfiguredError):
        registry.resolve_for_chat("openai")

    with pytest.raises(ProviderNotConfiguredError):
        registry.resolve_for_chat("claude")

    with pytest.raises(ProviderNotConfiguredError):
        registry.resolve_for_chat("deepseek")


def test_deepseek_cannot_be_silently_redirected_for_vision() -> None:
    settings = Settings(_env_file=None, GEMINI_API_KEY="test-gemini-placeholder-key", DEEPSEEK_API_KEY="test-ds-key")
    registry = ProviderRegistry(settings)

    with pytest.raises(ProviderUnsupportedCapabilityError):
        registry.resolve_for_vision("deepseek")
