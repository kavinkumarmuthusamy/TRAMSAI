import json
import time
from typing import Any

import httpx

from app.config import Settings
from app.providers.base import (
    AiProviderInterface,
    ProviderInvocationError,
    ProviderNotConfiguredError,
    ProviderTurnResult,
    sanitize_schema_for_llm,
)
from app.providers.gemini import _extract_json_block
from app.schemas import (
    AiHistoryTurn,
    AiToolCall,
    AiToolDefinition,
    AiToolExecutionOutput,
    AiUsageMetrics,
)
from app.security import redact_secrets


class OpenAiCompatibleProvider(AiProviderInterface):
    """Shared implementation for OpenAI-protocol providers (ChatGPT and DeepSeek)."""

    def __init__(
        self,
        *,
        provider_key: str,
        display_name: str,
        api_key: str,
        model: str,
        endpoint_url: str,
        supports_vision: bool,
        timeout: float,
    ) -> None:
        self.provider_key = provider_key
        self.display_name = display_name
        self._api_key = api_key.strip()
        self._model = model.strip()
        self._endpoint_url = endpoint_url
        self.supports_vision = supports_vision
        self.supports_tools = True
        self._timeout = timeout

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def is_enabled(self) -> bool:
        return bool(self._api_key)

    async def complete_chat_turn(
        self,
        *,
        system_prompt: str,
        user_message: str,
        history: list[AiHistoryTurn],
        tools: list[AiToolDefinition],
        tool_round_outputs: list[AiToolExecutionOutput],
    ) -> ProviderTurnResult:
        if not self.is_enabled:
            raise ProviderNotConfiguredError(
                f"{self.display_name} is disabled because its API key is not configured."
            )

        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for turn in history:
            messages.append({"role": turn.role, "content": turn.content})
        messages.append({"role": "user", "content": user_message})

        if tool_round_outputs:
            summary_items = [
                {
                    "tool": out.tool_name,
                    "succeeded": out.succeeded,
                    "result": json.loads(out.output_json) if out.output_json.startswith(("{", "[")) else out.output_json,
                }
                for out in tool_round_outputs
            ]
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "<VERIFIED_TRAMS_TOOL_RESULTS>\n"
                        f"{json.dumps(summary_items, ensure_ascii=False)}\n"
                        "</VERIFIED_TRAMS_TOOL_RESULTS>"
                    ),
                }
            )

        body: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": 0.1,
        }
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": sanitize_schema_for_llm(t.parameters_schema),
                    },
                }
                for t in tools
            ]

        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(
                    self._endpoint_url,
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    json=body,
                )
        except httpx.HTTPError as exc:
            raise ProviderInvocationError(f"{self.display_name} failed: {redact_secrets(str(exc))}") from exc

        latency_ms = int((time.perf_counter() - started) * 1000)
        if resp.status_code >= 400:
            raise ProviderInvocationError(
                f"{self.display_name} returned HTTP {resp.status_code}: {redact_secrets(resp.text[:280])}"
            )

        data = resp.json()
        usage_raw = data.get("usage") or {}
        prompt_tokens = int(usage_raw.get("prompt_tokens") or 0)
        completion_tokens = int(usage_raw.get("completion_tokens") or 0)
        total_tokens = int(usage_raw.get("total_tokens") or (prompt_tokens + completion_tokens))

        choice = ((data.get("choices") or [{}])[0].get("message") or {})
        reply_text = str(choice.get("content") or "").strip()

        tool_calls: list[AiToolCall] = []
        for idx, tc in enumerate(choice.get("tool_calls") or []):
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                parsed_args = {}
            if name and isinstance(parsed_args, dict):
                tool_calls.append(
                    AiToolCall(call_id=str(tc.get("id") or f"{self.provider_key}_{idx}"), tool_name=name, arguments=parsed_args)
                )

        return ProviderTurnResult(
            reply_text=reply_text,
            tool_calls=tool_calls,
            usage=AiUsageMetrics(
                provider_key=self.provider_key,
                model_name=self._model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                estimated_cost_usd=0.0,
                latency_ms=latency_ms,
            ),
        )

    async def extract_meter_json(
        self,
        *,
        instruction_prompt: str,
        mime_type: str,
        image_base64: str,
        images: list[tuple[str, str]] | None = None,
    ) -> tuple[dict[str, Any], AiUsageMetrics]:
        if not self.is_enabled:
            raise ProviderNotConfiguredError(
                f"{self.display_name} is disabled because its API key is not configured."
            )
        if not self.supports_vision:
            raise ProviderInvocationError(f"{self.display_name} does not support image analysis.")

        image_pairs = images if images else [(mime_type, image_base64)]
        content_blocks: list[dict[str, Any]] = [{"type": "text", "text": instruction_prompt}]
        for idx, (m_type, b64) in enumerate(image_pairs):
            if len(image_pairs) > 1:
                content_blocks.append({"type": "text", "text": f"[Image #{idx + 1} (index={idx})]"})
            content_blocks.append({"type": "image_url", "image_url": {"url": f"data:{m_type};base64,{b64}"}})

        body = {
            "model": self._model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "user",
                    "content": content_blocks,
                }
            ],
        }

        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(
                    self._endpoint_url,
                    headers={"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"},
                    json=body,
                )
        except httpx.HTTPError as exc:
            raise ProviderInvocationError(f"{self.display_name} vision failed: {redact_secrets(str(exc))}") from exc

        latency_ms = int((time.perf_counter() - started) * 1000)
        if resp.status_code >= 400:
            raise ProviderInvocationError(
                f"{self.display_name} vision HTTP {resp.status_code}: {redact_secrets(resp.text[:280])}"
            )

        data = resp.json()
        usage_raw = data.get("usage") or {}
        prompt_tokens = int(usage_raw.get("prompt_tokens") or 0)
        completion_tokens = int(usage_raw.get("completion_tokens") or 0)
        total_tokens = int(usage_raw.get("total_tokens") or (prompt_tokens + completion_tokens))
        raw_text = str((((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""))

        usage = AiUsageMetrics(
            provider_key=self.provider_key,
            model_name=self._model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=0.0,
            latency_ms=latency_ms,
        )
        return _extract_json_block(raw_text), usage


class OpenAiProvider(OpenAiCompatibleProvider):
    def __init__(self, settings: Settings) -> None:
        super().__init__(
            provider_key="openai",
            display_name="OpenAI (ChatGPT)",
            api_key=settings.openai_api_key,
            model=settings.openai_model or "gpt-4o-mini",
            endpoint_url="https://api.openai.com/v1/chat/completions",
            supports_vision=True,
            timeout=settings.request_timeout_seconds,
        )
