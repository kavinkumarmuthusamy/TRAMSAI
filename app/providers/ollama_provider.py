import json
import time
from typing import Any

import httpx

from app.providers.base import (
    AiProviderInterface,
    ProviderInvocationError,
    ProviderNotConfiguredError,
    ProviderTurnResult,
    ProviderUnsupportedCapabilityError,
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


class LocalOllamaProvider(AiProviderInterface):
    """Self-hosted Ollama local LLM provider (0 external API tokens)."""

    provider_key = "local"
    display_name = "Local Ollama LLM"

    def __init__(
        self,
        *,
        enabled: bool,
        base_url: str,
        model: str,
        timeout: float,
    ) -> None:
        self._enabled = enabled
        self._base_url = base_url.strip().rstrip("/")
        self._model = model.strip() or "llama3.2"
        self._timeout = timeout
        lowered = self._model.lower()
        self.supports_vision = any(tok in lowered for tok in ("vision", "llava", "minicpm", "qwen2-vl", "qwen2.5vl"))
        self.supports_tools = True

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def is_enabled(self) -> bool:
        return bool(self._enabled and self._base_url and self._model)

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
                "Local Ollama LLM is disabled (set LOCAL_LLM_ENABLED=true and run Ollama locally to enable it)."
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
            "stream": False,
            "options": {"temperature": 0.1},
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
                    f"{self._base_url}/api/chat",
                    headers={"Content-Type": "application/json"},
                    json=body,
                )
        except httpx.HTTPError as exc:
            raise ProviderInvocationError(f"Local Ollama failed: {redact_secrets(str(exc))}") from exc

        latency_ms = int((time.perf_counter() - started) * 1000)
        if resp.status_code >= 400:
            raise ProviderInvocationError(
                f"Local Ollama returned HTTP {resp.status_code}: {redact_secrets(resp.text[:280])}"
            )

        data = resp.json()
        message = data.get("message") or {}
        reply_text = str(message.get("content") or "").strip()

        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)
        total_tokens = prompt_tokens + completion_tokens

        tool_calls: list[AiToolCall] = []
        for idx, tc in enumerate(message.get("tool_calls") or []):
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or {}
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    raw_args = {}
            if name and isinstance(raw_args, dict):
                tool_calls.append(AiToolCall(call_id=f"local_{idx}", tool_name=name, arguments=raw_args))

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
            raise ProviderNotConfiguredError("Local Ollama LLM is disabled.")
        if not self.supports_vision:
            raise ProviderUnsupportedCapabilityError(
                f"Local Ollama model '{self._model}' is not configured for image OCR."
            )

        image_b64_list = [b64 for _, b64 in images] if images else [image_base64]

        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(
                    f"{self._base_url}/api/chat",
                    json={
                        "model": self._model,
                        "stream": False,
                        "messages": [
                            {
                                "role": "user",
                                "content": instruction_prompt,
                                "images": image_b64_list,
                            }
                        ],
                        "options": {"temperature": 0.1},
                    },
                )
        except httpx.HTTPError as exc:
            raise ProviderInvocationError(f"Local Ollama vision failed: {redact_secrets(str(exc))}") from exc

        latency_ms = int((time.perf_counter() - started) * 1000)
        if resp.status_code >= 400:
            raise ProviderInvocationError(
                f"Local Ollama vision returned HTTP {resp.status_code}: {redact_secrets(resp.text[:280])}"
            )

        data = resp.json()
        raw_text = str((data.get("message") or {}).get("content") or "")
        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)
        return (
            _extract_json_block(raw_text),
            AiUsageMetrics(
                provider_key=self.provider_key,
                model_name=self._model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                estimated_cost_usd=0.0,
                latency_ms=latency_ms,
            ),
        )
