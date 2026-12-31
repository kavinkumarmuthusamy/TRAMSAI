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
from app.schemas import (
    AiHistoryTurn,
    AiToolCall,
    AiToolDefinition,
    AiToolExecutionOutput,
    AiUsageMetrics,
)
from app.security import redact_secrets


def _estimate_gemini_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    low = model.lower()
    if "pro" in low:
        in_rate, out_rate = 1.25 / 1_000_000, 5.00 / 1_000_000
    else:
        # Gemini Flash baseline estimate
        in_rate, out_rate = 0.15 / 1_000_000, 0.60 / 1_000_000
    return round(prompt_tokens * in_rate + completion_tokens * out_rate, 6)


def _extract_json_block(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3:
            cleaned = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}


class GeminiProvider(AiProviderInterface):
    provider_key = "gemini"
    display_name = "Google Gemini"
    supports_vision = True
    supports_tools = True

    def __init__(self, settings: Settings) -> None:
        self._api_key = settings.gemini_api_key.strip()
        self._model = settings.gemini_model.strip() or "gemini-3.5-flash-lite"
        self._timeout = settings.request_timeout_seconds

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def is_enabled(self) -> bool:
        return bool(self._api_key)

    def _endpoint(self) -> str:
        return f"https://generativelanguage.googleapis.com/v1beta/models/{self._model}:generateContent"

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
            raise ProviderNotConfiguredError("Gemini provider is disabled because GEMINI_API_KEY is missing.")

        contents: list[dict[str, Any]] = []
        for turn in history:
            role = "model" if turn.role == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": turn.content}]})

        contents.append({"role": "user", "parts": [{"text": user_message}]})

        if tool_round_outputs:
            summary_items = [
                {
                    "tool": out.tool_name,
                    "succeeded": out.succeeded,
                    "result": json.loads(out.output_json) if out.output_json.startswith(("{", "[")) else out.output_json,
                }
                for out in tool_round_outputs
            ]
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": (
                                "<VERIFIED_TRAMS_TOOL_RESULTS>\n"
                                f"{json.dumps(summary_items, ensure_ascii=False)}\n"
                                "</VERIFIED_TRAMS_TOOL_RESULTS>\n"
                                "Use these verified TRAMS tool results to either respond clearly to the user, "
                                "ask for clarification if multiple candidates match, or request the next allowlisted tool."
                            )
                        }
                    ],
                }
            )

        body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 1500},
        }

        if tools:
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": sanitize_schema_for_llm(t.parameters_schema),
                        }
                        for t in tools
                    ]
                }
            ]

        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(
                    self._endpoint(),
                    headers={"x-goog-api-key": self._api_key, "Content-Type": "application/json"},
                    json=body,
                )
        except httpx.HTTPError as exc:
            raise ProviderInvocationError(f"Gemini request failed: {redact_secrets(str(exc))}") from exc

        latency_ms = int((time.perf_counter() - started) * 1000)
        if resp.status_code >= 400:
            raise ProviderInvocationError(
                f"Gemini returned HTTP {resp.status_code}: {redact_secrets(resp.text[:280])}"
            )

        data = resp.json()
        usage_meta = data.get("usageMetadata") or {}
        prompt_tokens = int(usage_meta.get("promptTokenCount") or 0)
        completion_tokens = int(usage_meta.get("candidatesTokenCount") or 0)
        total_tokens = int(usage_meta.get("totalTokenCount") or (prompt_tokens + completion_tokens))

        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []

        text_parts: list[str] = []
        tool_calls: list[AiToolCall] = []
        for idx, part in enumerate(parts):
            if "text" in part and isinstance(part["text"], str):
                text_parts.append(part["text"])
            elif "functionCall" in part and isinstance(part["functionCall"], dict):
                fc = part["functionCall"]
                name = str(fc.get("name") or "")
                args = fc.get("args") if isinstance(fc.get("args"), dict) else {}
                if name:
                    tool_calls.append(AiToolCall(call_id=f"gem_{idx}_{name}", tool_name=name, arguments=args))

        return ProviderTurnResult(
            reply_text="\n".join(text_parts).strip(),
            tool_calls=tool_calls,
            usage=AiUsageMetrics(
                provider_key=self.provider_key,
                model_name=self._model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                estimated_cost_usd=_estimate_gemini_cost(self._model, prompt_tokens, completion_tokens),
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
            raise ProviderNotConfiguredError("Gemini provider is disabled because GEMINI_API_KEY is missing.")

        image_pairs = images if images else [(mime_type, image_base64)]
        parts_payload: list[dict[str, Any]] = [{"text": instruction_prompt}]
        for idx, (m_type, b64) in enumerate(image_pairs):
            if len(image_pairs) > 1:
                parts_payload.append({"text": f"[Image #{idx + 1} (index={idx})]"})
            parts_payload.append({"inlineData": {"mimeType": m_type, "data": b64}})

        body = {
            "contents": [
                {
                    "role": "user",
                    "parts": parts_payload,
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 1200,
                "responseMimeType": "application/json",
            },
        }

        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.post(
                    self._endpoint(),
                    headers={"x-goog-api-key": self._api_key, "Content-Type": "application/json"},
                    json=body,
                )
        except httpx.HTTPError as exc:
            raise ProviderInvocationError(f"Gemini vision failed: {redact_secrets(str(exc))}") from exc

        latency_ms = int((time.perf_counter() - started) * 1000)
        if resp.status_code >= 400:
            raise ProviderInvocationError(
                f"Gemini vision returned HTTP {resp.status_code}: {redact_secrets(resp.text[:280])}"
            )

        data = resp.json()
        usage_meta = data.get("usageMetadata") or {}
        prompt_tokens = int(usage_meta.get("promptTokenCount") or 0)
        completion_tokens = int(usage_meta.get("candidatesTokenCount") or 0)
        total_tokens = int(usage_meta.get("totalTokenCount") or (prompt_tokens + completion_tokens))

        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        raw_text = "\n".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()

        usage = AiUsageMetrics(
            provider_key=self.provider_key,
            model_name=self._model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=_estimate_gemini_cost(self._model, prompt_tokens, completion_tokens),
            latency_ms=latency_ms,
        )
        return _extract_json_block(raw_text), usage
