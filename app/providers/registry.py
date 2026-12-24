from app.config import Settings
from app.providers.base import (
    AiProviderInterface,
    ProviderNotConfiguredError,
    ProviderUnsupportedCapabilityError,
)
from app.providers.claude_provider import ClaudeProvider
from app.providers.deepseek_provider import DeepSeekProvider
from app.providers.gemini import GeminiProvider
from app.providers.openai_provider import OpenAiProvider
from app.schemas import AiProviderStatusItem


class ProviderRegistry:
    """Resolves configured AI providers strictly; never silently redirects data to another provider."""

    def __init__(self, settings: Settings, extra_providers: dict[str, AiProviderInterface] | None = None) -> None:
        self._providers: dict[str, AiProviderInterface] = {
            "gemini": GeminiProvider(settings),
            "openai": OpenAiProvider(settings),
            "claude": ClaudeProvider(settings),
            "deepseek": DeepSeekProvider(settings),
        }
        if extra_providers and settings.allow_mock_llm_for_tests:
            self._providers.update(extra_providers)

    def list_statuses(self) -> list[AiProviderStatusItem]:
        return [provider.get_status() for provider in self._providers.values()]

    def resolve_for_chat(self, preferred_provider: str | None = None) -> AiProviderInterface:
        key = (preferred_provider or "gemini").strip().lower()
        provider = self._providers.get(key)
        if provider is None:
            raise ProviderNotConfiguredError(f"Unknown AI provider '{key}'.")
        if not provider.is_enabled:
            raise ProviderNotConfiguredError(
                f"{provider.display_name} ({provider.provider_key}) is disabled or not configured. "
                "Company data was not sent to any alternative provider."
            )
        return provider

    def resolve_for_vision(self, preferred_provider: str | None = None) -> AiProviderInterface:
        provider = self.resolve_for_chat(preferred_provider)
        if not provider.supports_vision:
            raise ProviderUnsupportedCapabilityError(
                f"{provider.display_name} does not support image/meter vision extraction. "
                "Please select Gemini, OpenAI, or Claude (data was not redirected automatically)."
            )
        return provider
