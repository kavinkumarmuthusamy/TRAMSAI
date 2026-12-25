import pytest

from app.config import Settings
from app.providers.base import (
    AiProviderInterface,
    ProviderInvocationError,
    ProviderNotConfiguredError,
    ProviderTurnResult,
    ProviderUnsupportedCapabilityError,
)
from app.providers.registry import ProviderRegistry
from app.schemas import AiHistoryTurn, AiToolDefinition, AiToolExecutionOutput, AiUsageMetrics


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


class _StubFailProvider(AiProviderInterface):
    def __init__(self, key: str, name: str, *, vision: bool, fail: bool = False) -> None:
        self.provider_key = key
        self.display_name = name
        self.supports_vision = vision
        self.supports_tools = True
        self._fail = fail

    @property
    def model_name(self) -> str:
        return f"{self.provider_key}-test-model"

    @property
    def is_enabled(self) -> bool:
        return True

    async def complete_chat_turn(
        self,
        *,
        system_prompt: str,
        user_message: str,
        history: list[AiHistoryTurn],
        tools: list[AiToolDefinition],
        tool_round_outputs: list[AiToolExecutionOutput],
    ) -> ProviderTurnResult:
        if self._fail:
            raise ProviderInvocationError(f"{self.display_name} returned HTTP 404")
        return ProviderTurnResult(
            reply_text=f"Handled by {self.provider_key}",
            usage=AiUsageMetrics(provider_key=self.provider_key, model_name=self.model_name, total_tokens=42),
        )

    async def extract_meter_json(self, *, instruction_prompt: str, mime_type: str, image_base64: str):
        if self._fail:
            raise ProviderInvocationError(f"{self.display_name} vision HTTP 429")
        return (
            {"meter_type": "odometer", "reading_value": 1200, "unit": "Kilometers", "confidence": 0.9},
            AiUsageMetrics(provider_key=self.provider_key, model_name=self.model_name, total_tokens=55),
        )


@pytest.mark.anyio
async def test_gemini_failure_fails_over_transparently_to_enabled_provider() -> None:
    settings = Settings(_env_file=None, ALLOW_MOCK_LLM_FOR_TESTS=True, ALLOW_PROVIDER_FAILOVER=True)
    registry = ProviderRegistry(
        settings,
        extra_providers={
            "gemini": _StubFailProvider("gemini", "Google Gemini", vision=True, fail=True),
            "openai": _StubFailProvider("openai", "OpenAI (ChatGPT)", vision=True, fail=False),
            "deepseek": _StubFailProvider("deepseek", "DeepSeek", vision=False, fail=False),
        },
    )

    turn, notice = await registry.complete_chat_with_failover(
        preferred_provider="gemini",
        allow_failover=True,
        system_prompt="sys",
        user_message="hi",
        history=[],
        tools=[],
        tool_round_outputs=[],
    )
    assert turn.usage.provider_key == "openai"
    assert notice is not None and "OpenAI" in notice and "Google Gemini failed" in notice

    # Strict opt-out raises instead of failing over
    with pytest.raises(ProviderInvocationError):
        await registry.complete_chat_with_failover(
            preferred_provider="gemini",
            allow_failover=False,
            system_prompt="sys",
            user_message="hi",
            history=[],
            tools=[],
            tool_round_outputs=[],
        )


@pytest.mark.anyio
async def test_vision_failover_skips_non_vision_deepseek_and_picks_claude() -> None:
    settings = Settings(
        _env_file=None,
        ALLOW_MOCK_LLM_FOR_TESTS=True,
        ALLOW_PROVIDER_FAILOVER=True,
        FALLBACK_PROVIDER_ORDER="deepseek,claude",
    )
    registry = ProviderRegistry(
        settings,
        extra_providers={
            "gemini": _StubFailProvider("gemini", "Google Gemini", vision=True, fail=True),
            "deepseek": _StubFailProvider("deepseek", "DeepSeek", vision=False, fail=False),
            "claude": _StubFailProvider("claude", "Anthropic Claude", vision=True, fail=False),
        },
    )

    parsed, usage, notice = await registry.extract_vision_with_failover(
        preferred_provider="gemini",
        allow_failover=True,
        instruction_prompt="read meter",
        mime_type="image/jpeg",
        image_base64="abcd",
    )
    assert parsed["reading_value"] == 1200
    assert usage.provider_key == "claude"
    assert notice is not None and "Claude" in notice
