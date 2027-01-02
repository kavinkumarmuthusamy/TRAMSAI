import asyncio
import inspect
from typing import Any

from app.config import Settings
from app.providers.base import (
    AiProviderInterface,
    ProviderInvocationError,
    ProviderNotConfiguredError,
    ProviderTurnResult,
    ProviderUnsupportedCapabilityError,
)
from app.providers.claude_provider import ClaudeProvider
from app.providers.deepseek_provider import DeepSeekProvider
from app.providers.gemini import GeminiProvider, _extract_json_block
from app.providers.ollama_provider import LocalOllamaProvider
from app.providers.openai_provider import OpenAiProvider
from app.schemas import (
    AiHistoryTurn,
    AiProviderStatusItem,
    AiToolDefinition,
    AiToolExecutionOutput,
    AiUsageMetrics,
)


def summarize_provider_error(raw: str) -> str:
    """Produces a clean, non-technical summary of an upstream AI HTTP error (never dumps raw JSON)."""
    low = (raw or "").lower()
    if "429" in low or "quota" in low or "exceeded" in low or "billing" in low or "no credits" in low:
        return "Quota limit reached"
    if "402" in low or "insufficient balance" in low or "insufficient_balance" in low:
        return "Insufficient balance"
    if "credit balance" in low or "too low" in low:
        return "Credits unavailable"
    if "function_declarations" in low or "schema" in low or "invalid_argument" in low:
        return "Request format error"
    if "400" in low:
        return "Request unavailable"
    if "401" in low or "403" in low or "api key" in low:
        return "Invalid credentials"
    if "404" in low or "no longer available" in low:
        return "Model unavailable"
    if "timeout" in low or "timed out" in low:
        return "Timed out"
    return "Temporarily unavailable"


class ProviderRegistry:
    """Resolves configured AI providers and executes explicit opt-in failover across enabled providers."""

    def __init__(self, settings: Settings, extra_providers: dict[str, AiProviderInterface] | None = None) -> None:
        self.settings = settings
        self._settings = settings
        self._providers: dict[str, AiProviderInterface] = {
            "gemini": GeminiProvider(settings),
            "openai": OpenAiProvider(settings),
            "claude": ClaudeProvider(settings),
            "deepseek": DeepSeekProvider(settings),
            "local": LocalOllamaProvider(
                enabled=settings.local_llm_enabled,
                base_url=settings.local_llm_base_url,
                model=settings.local_llm_model,
                timeout=settings.request_timeout_seconds,
            ),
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

    def _build_candidates(
        self,
        preferred_provider: str | None,
        *,
        require_vision: bool,
        allow_failover: bool | None,
    ) -> list[AiProviderInterface]:
        failover_enabled = (
            self._settings.allow_provider_failover if allow_failover is None else bool(allow_failover)
        )
        raw_pref = (preferred_provider or "").strip().lower()
        local_provider = self._providers.get("local")
        local_eligible = bool(
            local_provider and local_provider.is_enabled and (not require_vision or local_provider.supports_vision)
        )
        if raw_pref in {"", "auto"}:
            primary_key = "local" if local_eligible else "gemini"
        else:
            primary_key = raw_pref

        primary = self._providers.get(primary_key)
        if primary is None:
            raise ProviderNotConfiguredError(f"Unknown AI provider '{primary_key}'.")

        if not primary.is_enabled:
            # Explicit selection of an unconfigured non-primary provider always stays strict.
            if not failover_enabled or (raw_pref not in {"", "auto", "gemini"}):
                raise ProviderNotConfiguredError(
                    f"{primary.display_name} ({primary.provider_key}) is disabled or not configured. "
                    "Company data was not sent to any alternative provider."
                )

        if primary.is_enabled and require_vision and not primary.supports_vision and not failover_enabled:
            raise ProviderUnsupportedCapabilityError(
                f"{primary.display_name} does not support image/meter vision extraction. "
                "Please select Gemini, OpenAI, or Claude (data was not redirected automatically)."
            )

        candidates: list[AiProviderInterface] = []
        seen: set[str] = set()

        def _append_if_eligible(prov: AiProviderInterface | None) -> None:
            if prov is None or prov.provider_key in seen or not prov.is_enabled:
                return
            if require_vision and not prov.supports_vision:
                return
            seen.add(prov.provider_key)
            candidates.append(prov)

        _append_if_eligible(primary)

        if failover_enabled:
            order = [
                p.strip().lower()
                for p in (self._settings.fallback_provider_order or "openai,claude,deepseek").split(",")
                if p.strip()
            ]
            # Try gemini first when failing over from local/auto, then configured fallback chain
            fallback_keys = (["gemini"] if primary_key == "local" else []) + [
                *order,
                "gemini",
                "openai",
                "claude",
                "deepseek",
                "local",
            ]
            for key in fallback_keys:
                _append_if_eligible(self._providers.get(key))

        if not candidates:
            if require_vision:
                raise ProviderNotConfiguredError(
                    "No vision-capable AI provider is enabled (configure GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY)."
                )
            raise ProviderNotConfiguredError(
                f"{primary.display_name} is disabled and no fallback AI provider is configured."
            )

        return candidates

    async def complete_chat_with_failover(
        self,
        *,
        preferred_provider: str | None,
        allow_failover: bool | None,
        system_prompt: str,
        user_message: str,
        history: list[AiHistoryTurn],
        tools: list[AiToolDefinition],
        tool_round_outputs: list[AiToolExecutionOutput],
    ) -> tuple[ProviderTurnResult, str | None]:
        candidates = self._build_candidates(
            preferred_provider,
            require_vision=False,
            allow_failover=allow_failover,
        )

        primary = candidates[0]
        failures: list[str] = []

        for idx, provider in enumerate(candidates):
            try:
                result = await provider.complete_chat_turn(
                    system_prompt=system_prompt,
                    user_message=user_message,
                    history=history,
                    tools=tools,
                    tool_round_outputs=tool_round_outputs,
                )
                if not result.reply_text.strip() and not result.tool_calls:
                    raise ProviderInvocationError(f"{provider.display_name} returned an empty response.")
                notice: str | None = None
                if idx > 0 and failures:
                    notice = (
                        f"{primary.display_name} failed ({summarize_provider_error(failures[0])}); "
                        f"answered using {provider.display_name} ({provider.model_name})."
                    )
                return result, notice
            except ProviderInvocationError as exc:
                failures.append(f"{provider.display_name}: {summarize_provider_error(str(exc))}")
                continue

        raise ProviderInvocationError("AI providers are currently unavailable (" + " · ".join(failures) + ").")

    async def extract_vision_with_failover(
        self,
        *,
        preferred_provider: str | None,
        allow_failover: bool | None,
        instruction_prompt: str,
        mime_type: str,
        image_base64: str,
        images: list[tuple[str, str]] | None = None,
        accept_any_json: bool = False,
    ) -> tuple[dict[str, Any], AiUsageMetrics, str | None]:
        candidates = self._build_candidates(
            preferred_provider,
            require_vision=True,
            allow_failover=allow_failover,
        )

        primary = candidates[0]
        failures: list[str] = []
        best_partial: tuple[dict[str, Any], AiUsageMetrics, str | None] | None = None

        def _is_weak_vision_result(parsed: dict[str, Any]) -> bool:
            mt = str(parsed.get("meter_type") or "unknown").lower()
            conf = float(parsed.get("confidence") or 0.0) if isinstance(parsed.get("confidence"), (int, float)) else 0.0
            has_val = (
                parsed.get("reading_value") is not None
                or parsed.get("bill_amount") is not None
                or bool(parsed.get("license_no"))
                or bool(parsed.get("vehicle_hint"))
                or bool(parsed.get("brand_hint"))
                or bool(parsed.get("implement_category_hint"))
                or bool(parsed.get("implement_name_hint"))
            )
            return mt == "unknown" or (not has_val and conf < 0.65)

        for idx, provider in enumerate(candidates):
            try:
                sig = inspect.signature(provider.extract_meter_json)
                if "images" in sig.parameters and images:
                    parsed, usage = await provider.extract_meter_json(
                        instruction_prompt=instruction_prompt,
                        mime_type=mime_type,
                        image_base64=image_base64,
                        images=images,
                    )
                else:
                    parsed, usage = await provider.extract_meter_json(
                        instruction_prompt=instruction_prompt,
                        mime_type=mime_type,
                        image_base64=image_base64,
                    )
                notice: str | None = None
                if idx > 0 and failures:
                    notice = (
                        f"{primary.display_name} was unavailable ({summarize_provider_error(failures[0])}); "
                        f"extracted using {provider.display_name} ({provider.model_name})."
                    )
                if not accept_any_json and _is_weak_vision_result(parsed) and idx + 1 < len(candidates):
                    if best_partial is None:
                        best_partial = (parsed, usage, notice)
                    failures.append(f"{provider.display_name}: incomplete extraction")
                    continue
                return parsed, usage, notice
            except ProviderInvocationError as exc:
                failures.append(f"{provider.display_name}: {summarize_provider_error(str(exc))}")
                continue

        if best_partial is not None:
            return best_partial

        raise ProviderInvocationError("Vision AI providers are currently unavailable (" + " · ".join(failures) + ").")

    async def complete_json_multi_ai(
        self,
        *,
        preferred_provider: str | None = None,
        use_multi_ai: bool = True,
        system_prompt: str,
        user_message: str,
    ) -> tuple[list[tuple[str, str, dict[str, Any], AiUsageMetrics]], AiUsageMetrics, str | None]:
        """Queries up to all enabled 3rd-party AI providers in parallel to enrich and cross-verify structured JSON."""
        raw_pref = (preferred_provider or "").strip().lower()
        third_party_order = ["gemini", "openai", "claude", "deepseek", "local"]

        selected: list[AiProviderInterface] = []
        if raw_pref and raw_pref not in {"", "auto", "multi", "all"}:
            prov = self._providers.get(raw_pref)
            if prov is not None and prov.is_enabled:
                selected.append(prov)
        else:
            for key in third_party_order:
                prov = self._providers.get(key)
                if prov is not None and prov.is_enabled:
                    selected.append(prov)
                    if not use_multi_ai:
                        break

        if not selected:
            return (
                [],
                AiUsageMetrics(provider_key="local-kb", model_name="trams-rto-kb", total_tokens=0),
                None,
            )

        async def _call_one(prov: AiProviderInterface):
            turn = await prov.complete_chat_turn(
                system_prompt=system_prompt,
                user_message=user_message,
                history=[],
                tools=[],
                tool_round_outputs=[],
            )
            parsed = _extract_json_block(turn.reply_text or "")
            return prov.provider_key, prov.model_name, parsed, turn.usage

        outcomes = await asyncio.gather(*(_call_one(p) for p in selected), return_exceptions=True)
        successes: list[tuple[str, str, dict[str, Any], AiUsageMetrics]] = []
        failures: list[str] = []
        prompt_tok = 0
        comp_tok = 0
        total_tok = 0
        cost = 0.0
        max_lat = 0

        for idx, res in enumerate(outcomes):
            if isinstance(res, Exception):
                failures.append(f"{selected[idx].display_name}: {str(res)[:90]}")
                continue
            pkey, mname, parsed, usage = res
            prompt_tok += usage.prompt_tokens
            comp_tok += usage.completion_tokens
            total_tok += usage.total_tokens
            cost += usage.estimated_cost_usd
            max_lat = max(max_lat, usage.latency_ms)
            if parsed:
                successes.append((pkey, mname, parsed, usage))

        agg_key = (
            "multi-ai"
            if len(successes) > 1
            else (successes[0][0] if successes else selected[0].provider_key)
        )
        agg_model = (
            "+".join(s[0] for s in successes)
            if len(successes) > 1
            else (successes[0][1] if successes else selected[0].model_name)
        )
        agg_usage = AiUsageMetrics(
            provider_key=agg_key,
            model_name=agg_model[:80],
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            total_tokens=total_tok,
            estimated_cost_usd=round(cost, 6),
            latency_ms=max_lat,
        )
        # Suppress noisy secondary-provider billing/HTTP errors whenever at least one configured AI succeeded.
        notice: str | None = None
        if failures and not successes:
            def _clean_fail(msg: str) -> str:
                low = msg.lower()
                name = msg.split(":", 1)[0].strip() if ":" in msg else "AI Provider"
                if "429" in low or "quota" in low or "exceeded" in low:
                    return f"{name}: quota limit reached"
                if "credit balance" in low or "400" in low:
                    return f"{name}: credit balance unavailable"
                if "401" in low or "403" in low:
                    return f"{name}: credentials need update"
                return f"{name}: temporarily unavailable"

            notice = " · ".join(_clean_fail(f) for f in failures[:2])
        return successes, agg_usage, notice
