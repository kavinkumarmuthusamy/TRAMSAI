from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from app.schemas import AiHistoryTurn, AiProviderStatusItem, AiToolCall, AiToolDefinition, AiToolExecutionOutput, AiUsageMetrics


class ProviderNotConfiguredError(RuntimeError):
    """Raised when the requested AI provider is disabled or missing its API key."""


class ProviderUnsupportedCapabilityError(RuntimeError):
    """Raised when a provider does not support the requested capability (e.g. Vision)."""


class ProviderInvocationError(RuntimeError):
    """Raised when an upstream LLM HTTP request fails safely without leaking secrets."""


@dataclass
class ProviderTurnResult:
    reply_text: str
    tool_calls: list[AiToolCall] = field(default_factory=list)
    usage: AiUsageMetrics = field(default_factory=lambda: AiUsageMetrics(provider_key="unknown", model_name="unknown"))


def sanitize_schema_for_llm(schema: dict[str, Any]) -> dict[str, Any]:
    """Produces clean OpenAPI/JSON-Schema subset compatible with Gemini, OpenAI, Claude, and DeepSeek."""
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    cleaned: dict[str, Any] = {}
    for k, v in schema.items():
        if k in {"additionalProperties", "$schema", "title"}:
            continue
        if k == "properties" and isinstance(v, dict):
            cleaned["properties"] = {pk: sanitize_schema_for_llm(pv) for pk, pv in v.items()}
        elif k == "items" and isinstance(v, dict):
            cleaned["items"] = sanitize_schema_for_llm(v)
        else:
            cleaned[k] = v
    if "type" not in cleaned and "properties" in cleaned:
        cleaned["type"] = "object"
    if cleaned.get("type") == "array" and not isinstance(cleaned.get("items"), dict):
        cleaned["items"] = {"type": "object"}
    return cleaned


class AiProviderInterface(ABC):
    provider_key: str
    display_name: str
    supports_vision: bool
    supports_tools: bool

    @property
    @abstractmethod
    def model_name(self) -> str:
        ...

    @property
    @abstractmethod
    def is_enabled(self) -> bool:
        ...

    def get_status(self) -> AiProviderStatusItem:
        reason = None if self.is_enabled else f"{self.display_name} API key is not configured; provider is disabled."
        return AiProviderStatusItem(
            provider_key=self.provider_key,
            display_name=self.display_name,
            model_name=self.model_name,
            enabled=self.is_enabled,
            supports_vision=self.supports_vision,
            supports_tools=self.supports_tools,
            reason=reason,
        )

    @abstractmethod
    async def complete_chat_turn(
        self,
        *,
        system_prompt: str,
        user_message: str,
        history: list[AiHistoryTurn],
        tools: list[AiToolDefinition],
        tool_round_outputs: list[AiToolExecutionOutput],
    ) -> ProviderTurnResult:
        ...

    @abstractmethod
    async def extract_meter_json(
        self,
        *,
        instruction_prompt: str,
        mime_type: str,
        image_base64: str,
    ) -> tuple[dict[str, Any], AiUsageMetrics]:
        ...
