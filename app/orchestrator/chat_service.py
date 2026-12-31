import json
from typing import Any

from app.language.normalizer import normalize_user_query
from app.orchestrator.inbuilt_open_data import try_resolve_open_data
from app.orchestrator.inbuilt_solver import try_resolve_inbuilt
from app.orchestrator.local_learner import (
    format_tool_outputs_locally,
    try_resolve_locally,
)
from app.orchestrator.system_prompt import build_system_prompt
from app.providers.registry import ProviderRegistry
from app.rag.store import ApprovedRagStore
from app.schemas import (
    AiChatTurnRequest,
    AiChatTurnResponse,
    AiClarificationOption,
)
from app.security import sanitize_and_detect_injection


def _try_parse_clarification(text: str) -> tuple[str, list[AiClarificationOption]] | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3:
            cleaned = "\n".join(lines[1:-1]).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed: Any = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or not parsed.get("clarification"):
        return None
    question = str(parsed.get("question") or "Could you clarify which record you mean?").strip()
    options: list[AiClarificationOption] = []
    for raw_opt in parsed.get("options") or []:
        if isinstance(raw_opt, dict) and raw_opt.get("label"):
            options.append(
                AiClarificationOption(
                    label=str(raw_opt["label"]),
                    value=str(raw_opt.get("value") or raw_opt["label"]),
                    metadata=raw_opt.get("metadata") if isinstance(raw_opt.get("metadata"), dict) else {},
                )
            )
    return question, options


async def run_chat_turn(
    req: AiChatTurnRequest,
    registry: ProviderRegistry,
    rag_store: ApprovedRagStore,
) -> AiChatTurnResponse:
    lang = normalize_user_query(req.message, req.language, req.reference_date)

    # Scan untrusted media context and message for prompt injection signals
    msg_check = sanitize_and_detect_injection(req.message, max_chars=2500)
    media_injection = bool(req.media_context and (
        req.media_context.injection_detected
        or sanitize_and_detect_injection(req.media_context.raw_ocr_text).injection_detected
        or sanitize_and_detect_injection(req.media_context.extracted_summary).injection_detected
    ))
    injection_warning: str | None = None
    if msg_check.injection_detected or media_injection:
        injection_warning = (
            "Suspicious instruction-like text detected inside uploaded content/message and safely neutralized."
        )

    citations = rag_store.search(lang.normalized_english_hint, top_k=5) if req.use_rag else []
    settings = getattr(registry, "settings", None)
    local_cache_enabled = getattr(settings, "enable_local_skill_cache", True)
    inbuilt_ai_enabled = getattr(settings, "enable_inbuilt_local_ai", True)
    pref_key = (req.preferred_provider or "").strip().lower()
    bypass_cache = pref_key.startswith("cloud:")

    is_tool_turn = bool(req.tool_round_outputs)
    if req.tool_round_outputs and pref_key in {"local-cache", "local-inbuilt"}:
        res = format_tool_outputs_locally(req, lang, [])
        if pref_key == "local-inbuilt":
            res.usage.provider_key = "local-inbuilt"
            res.usage.model_name = "trams-inbuilt-nlp"
        return res

    if local_cache_enabled and not bypass_cache and not req.tool_round_outputs:
        local_hit = try_resolve_locally(req, lang, citations)
        if local_hit is not None:
            if local_hit.status == "tool_calls":
                local_hit.citations = []
            return local_hit

    if not bypass_cache and not req.tool_round_outputs:
        open_data_hit = await try_resolve_open_data(req, lang, settings)
        if open_data_hit is not None:
            return open_data_hit

    if inbuilt_ai_enabled and not bypass_cache and not req.tool_round_outputs:
        inbuilt_hit = try_resolve_inbuilt(req, lang, citations)
        if inbuilt_hit is not None:
            if inbuilt_hit.status == "tool_calls":
                inbuilt_hit.citations = []
            return inbuilt_hit

    effective_preferred = req.preferred_provider
    if effective_preferred and effective_preferred.strip().lower().startswith("cloud:"):
        effective_preferred = effective_preferred.split(":", 1)[1].strip() or None

    system_prompt = build_system_prompt(req, lang, citations, req.approved_feedback_hints)

    turn_result, fallback_notice = await registry.complete_chat_with_failover(
        preferred_provider=effective_preferred,
        allow_failover=req.allow_failover,
        system_prompt=system_prompt,
        user_message=lang.normalized_english_hint,
        history=req.history,
        tools=req.permitted_tools,
        tool_round_outputs=req.tool_round_outputs,
    )

    # Enforce strict allowlist: filter out any tool call not explicitly in .NET's permitted_tools
    permitted_names = {t.name for t in req.permitted_tools}
    valid_calls = [tc for tc in turn_result.tool_calls if tc.tool_name in permitted_names]
    rejected_calls = [tc for tc in turn_result.tool_calls if tc.tool_name not in permitted_names]

    if valid_calls:
        return AiChatTurnResponse(
            status="tool_calls",
            reply=turn_result.reply_text,
            detected_language=lang.detected_language,
            normalized_query_hint=lang.normalized_english_hint,
            tool_calls=valid_calls,
            citations=[],
            usage=turn_result.usage,
            injection_warning=injection_warning,
            fallback_notice=fallback_notice,
        )

    if rejected_calls and not turn_result.reply_text:
        return AiChatTurnResponse(
            status="denied",
            reply="You do not have permission to perform that requested action.",
            detected_language=lang.detected_language,
            normalized_query_hint=lang.normalized_english_hint,
            citations=citations,
            usage=turn_result.usage,
            injection_warning=injection_warning,
            fallback_notice=fallback_notice,
        )

    clarification = _try_parse_clarification(turn_result.reply_text)
    if clarification is not None:
        question, options = clarification
        return AiChatTurnResponse(
            status="clarification",
            reply=question,
            detected_language=lang.detected_language,
            normalized_query_hint=lang.normalized_english_hint,
            clarification_options=options,
            citations=[] if is_tool_turn else citations,
            usage=turn_result.usage,
            injection_warning=injection_warning,
            fallback_notice=fallback_notice,
        )

    return AiChatTurnResponse(
        status="final_answer",
        reply=turn_result.reply_text or "I could not generate a response for that request.",
        detected_language=lang.detected_language,
        normalized_query_hint=lang.normalized_english_hint,
        citations=[] if is_tool_turn else citations,
        usage=turn_result.usage,
        injection_warning=injection_warning,
        fallback_notice=fallback_notice,
    )
