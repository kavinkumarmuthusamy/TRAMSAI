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


class ClaudeProvider(AiProviderInterface):
    provider_key = "claude"
    display_name = "Anthropic Claude"
    supports_vision = True
    supports_tools = True

    def __init__(self, settings: Settings) -> None:
        self._api_key = settings.anthropic_api_key.strip()
        self._model = settings.anthropic_model.strip() or "claude-sonnet-4-20250514"
        self._timeout = settings.request_timeout_seconds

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
                "Anthropic Claude is disabled because ANTHROPIC_API_KEY is not configured."
            )

        messages: list[dict[str, Any]] = [
            {"role": t.role, "content": t.content} for t in history
        ]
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
            "max_tokens": 1500,
            "temperature": 0.1,
            "system": system_prompt,
            "messages": messages,
        }
        if tools:
            body["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": sanitize_schema_for_llm(t.parameters_schema),
                }
                for t in tools
            ]

        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": self._api_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json=body,
                )
        except httpx.HTTPError as exc:
            raise ProviderInvocationError(f"Claude request failed: {redact_secrets(str(exc))}") from exc

        latency_ms = int((time.perf_counter() - started) * 1000)
        if resp.status_code >= 400:
            raise ProviderInvocationError(
                f"Claude returned HTTP {resp.status_code}: {redact_secrets(resp.text[:280])}"
            )

        data = resp.json()
        usage_raw = data.get("usage") or {}
        prompt_tokens = int(usage_raw.get("input_tokens") or 0)
        completion_tokens = int(usage_raw.get("output_tokens") or 0)

        text_parts: list[str] = []
        tool_calls: list[AiToolCall] = []
        for idx, block in enumerate(data.get("content") or []):
            b_type = block.get("type")
            if b_type == "text":
                text_parts.append(str(block.get("text") or ""))
            elif b_type == "tool_use":
                name = str(block.get("name") or "")
                args = block.get("input") if isinstance(block.get("input"), dict) else {}
                if name:
                    tool_calls.append(
                        AiToolCall(call_id=str(block.get("id") or f"claude_{idx}"), tool_name=name, arguments=args)
                    )

        return ProviderTurnResult(
            reply_text="\n".join(text_parts).strip(),
            tool_calls=tool_calls,
            usage=AiUsageMetrics(
                provider_key=self.provider_key,
                model_name=self._model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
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
                "Anthropic Claude is disabled because ANTHROPIC_API_KEY is not configured."
            )

        image_pairs = images if images else [(mime_type, image_base64)]
        content_blocks: list[dict[str, Any]] = []
        for idx, (m_type, b64) in enumerate(image_pairs):
            if len(image_pairs) > 1:
                content_blocks.append({"type": "text", "text": f"[Image #{idx + 1} (index={idx})]"})
            content_blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": m_type,
                        "data": b64,
                    },
                }
            )
        content_blocks.append({"type": "text", "text": instruction_prompt})

        body = {
            "model": self._model,
            "max_tokens": 1200,
            "temperature": 0.0,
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
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": self._api_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json=body,
                )
        except httpx.HTTPError as exc:
            raise ProviderInvocationError(f"Claude vision failed: {redact_secrets(str(exc))}") from exc

        latency_ms = int((time.perf_counter() - started) * 1000)
        if resp.status_code >= 400:
            raise ProviderInvocationError(
                f"Claude vision returned HTTP {resp.status_code}: {redact_secrets(resp.text[:280])}"
            )

        data = resp.json()
        usage_raw = data.get("usage") or {}
        prompt_tokens = int(usage_raw.get("input_tokens") or 0)
        completion_tokens = int(usage_raw.get("output_tokens") or 0)
        raw_text = "\n".join(
            str(b.get("text") or "") for b in (data.get("content") or []) if b.get("type") == "text"
        )
        usage = AiUsageMetrics(
            provider_key=self.provider_key,
            model_name=self._model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            estimated_cost_usd=0.0,
            latency_ms=latency_ms,
        )
        return _extract_json_block(raw_text), usage
