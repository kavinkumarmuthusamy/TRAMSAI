from datetime import date, timedelta
import json
import re
import time
from typing import Any

from app.language.normalizer import LanguageAnalysis, normalize_user_query
from app.schemas import (
    AiApprovedFeedbackHint,
    AiChatTurnRequest,
    AiChatTurnResponse,
    AiRagCitation,
    AiToolCall,
    AiToolExecutionOutput,
    AiUsageMetrics,
)

LOCAL_SKILL_PREFIX = "[LOCAL_SKILL]"
LOCAL_QA_PREFIX = "[LOCAL_QA]"

_STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "to", "for", "of", "in", "on", "at",
    "me", "my", "please", "pls", "bro", "sir", "trams", "do", "give", "show", "tell",
    "that", "this", "what", "how", "much", "ku", "aa", "la", "da", "paa", "panna", "pannu",
}
_VEHICLE_RE = re.compile(
    r"\b(?!(?:rs|in|to|on|of|at|by|no|pm|am)\b)([A-Z]{2}(?:\s*-?\s*\d{1,2}\s*[A-Z]{1,3}\s*\d{1,4}|\s*-?\s*\d{2}\s+\d{3,4}|-?\d{2,6}))\b",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_SINGLE_NUMERIC_FIELDS = (
    "amount",
    "collectedAmount",
    "readingValue",
    "serviceReading",
    "nextServiceReading",
    "quantity",
    "ratePerUnit",
    "incentive",
)


def parse_local_hint(hint: AiApprovedFeedbackHint) -> dict[str, Any] | None:
    raw = (hint.corrected_guidance or "").strip()
    if raw.startswith(LOCAL_SKILL_PREFIX):
        payload_str = raw[len(LOCAL_SKILL_PREFIX) :].strip()
    elif raw.startswith(LOCAL_QA_PREFIX):
        payload_str = raw[len(LOCAL_QA_PREFIX) :].strip()
    else:
        return None
    try:
        parsed = json.loads(payload_str)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def format_hint_for_system_prompt(hint: AiApprovedFeedbackHint) -> str:
    parsed = parse_local_hint(hint)
    if parsed and parsed.get("kind") == "tool_recipe":
        tool_name = parsed.get("toolName") or "unknown_tool"
        args = json.dumps(parsed.get("argumentsTemplate") or {}, ensure_ascii=False)
        return f'- Example: "{hint.prompt_example}" -> Learned local recipe: tool `{tool_name}` with {args}'
    if parsed and parsed.get("kind") == "qa":
        ans = str(parsed.get("answer") or "")[:220]
        return f'- Example: "{hint.prompt_example}" -> Verified local answer: {ans}'
    return f'- Example: "{hint.prompt_example}" -> Verified guidance: {hint.corrected_guidance}'


def _resolved_date_map(lang: LanguageAnalysis, reference_date: str) -> dict[str, str]:
    try:
        ref = date.fromisoformat(reference_date)
    except ValueError:
        ref = date.today()
    mapping = {
        "today": ref.isoformat(),
        "yesterday": (ref - timedelta(days=1)).isoformat(),
        "tomorrow": (ref + timedelta(days=1)).isoformat(),
    }
    for entry in lang.resolved_dates:
        if "=" in entry:
            key, val = entry.split("=", 1)
            mapping[key.strip().lower()] = val.strip()
    return mapping


def _extract_non_vehicle_numbers(text: str) -> list[float]:
    without_vehicles = _VEHICLE_RE.sub(" ", text or "")
    without_dates = _ISO_DATE_RE.sub(" ", without_vehicles)
    found: list[float] = []
    for tok in re.findall(r"(?<![A-Za-z])\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z])", without_dates):
        cleaned = tok.replace(",", "")
        try:
            val = float(cleaned)
            found.append(int(val) if val.is_integer() else val)
        except ValueError:
            continue
    return found


def _extract_vehicle_plate(text: str) -> str | None:
    m = _VEHICLE_RE.search(text or "")
    if not m:
        return None
    return re.sub(r"\s+", "", m.group(1)).upper()


def _structural_tokens(text: str, reference_date: str) -> tuple[str, set[str]]:
    norm = normalize_user_query(text, "auto", reference_date)
    combined = f"{norm.normalized_english_hint} {text}"
    no_veh = _VEHICLE_RE.sub(" ", combined)
    no_dates = _ISO_DATE_RE.sub(" ", no_veh)
    raw_words = re.findall(r"[a-zA-Z\u0B80-\u0BFF\u0900-\u097F]+", no_dates.lower())
    tokens = {w for w in raw_words if len(w) > 1 and w not in _STOP_WORDS}
    canonical = " ".join(sorted(tokens))
    return canonical, tokens


def _token_similarity(a_text: str, a_tokens: set[str], b_text: str, b_tokens: set[str]) -> float:
    if not a_text or not b_text:
        return 0.0
    if a_text == b_text:
        return 1.0
    if not a_tokens or not b_tokens:
        return 0.0
    overlap = len(a_tokens & b_tokens)
    union = len(a_tokens | b_tokens)
    dice = (2.0 * overlap) / (len(a_tokens) + len(b_tokens))
    jaccard = overlap / union
    return max(jaccard, dice * 0.96) if overlap >= 2 else jaccard


def _resolve_recipe_arguments(
    template_args: dict[str, Any],
    *,
    is_write: bool,
    query_text: str,
    example_text: str,
    lang: LanguageAnalysis,
    reference_date: str,
) -> dict[str, Any] | None:
    resolved = dict(template_args)
    dates = _resolved_date_map(lang, reference_date)
    explicit_rel = {
        entry.split("=", 1)[0].strip().lower(): entry.split("=", 1)[1].strip()
        for entry in lang.resolved_dates
        if "=" in entry
    }
    iso_dates_in_query = _ISO_DATE_RE.findall(query_text)

    # 1. Replace relative date tokens and explicit date overrides from current query
    for key, val in list(resolved.items()):
        if isinstance(val, str):
            low = val.strip().lower()
            if low == "{today}":
                resolved[key] = explicit_rel.get("yesterday") or explicit_rel.get("tomorrow") or dates["today"]
            elif low == "{yesterday}":
                resolved[key] = explicit_rel.get("today") or explicit_rel.get("tomorrow") or dates["yesterday"]
            elif low == "{tomorrow}":
                resolved[key] = explicit_rel.get("today") or explicit_rel.get("yesterday") or dates["tomorrow"]
            elif iso_dates_in_query and "date" in key.lower():
                resolved[key] = iso_dates_in_query[0]

    # 2. Replace vehicle number if current query specifies one
    query_veh = _extract_vehicle_plate(query_text)
    if query_veh:
        old_veh = str(resolved.get("vehicleNumber") or "").replace(" ", "").upper()
        if "vehicleNumber" in resolved or old_veh:
            resolved["vehicleNumber"] = query_veh
            if old_veh and old_veh != query_veh:
                resolved.pop("vehicleId", None)

    # 3. For writes, safely check/substitute numeric values so we NEVER save stale numbers
    if is_write:
        numeric_keys = [
            k
            for k in _SINGLE_NUMERIC_FIELDS
            if k in resolved and isinstance(resolved[k], (int, float))
        ]
        query_nums = _extract_non_vehicle_numbers(query_text)
        example_nums = _extract_non_vehicle_numbers(example_text)

        if len(numeric_keys) == 1:
            if len(query_nums) == 1:
                resolved[numeric_keys[0]] = query_nums[0]
            elif len(query_nums) == 0 and query_text.strip().lower() != example_text.strip().lower():
                return None
        elif len(numeric_keys) > 1:
            if query_nums != example_nums:
                return None

    return resolved


_ENTITY_BOUND_KEYS = {
    "customerId", "customerName", "driverId", "crewName", "expenseId", "jobId",
    "vendorName", "maintenanceTypeId", "maintenanceTypeName", "categoryName",
    "title", "implementId", "implementName", "jobKey",
}
_SAFE_REL_DATE_TOKENS = {
    "today", "yesterday", "tomorrow", "inniku", "innaiku", "indru", "nethu", "netru", "naalai", "kal", "aaj",
}


def try_resolve_locally(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    citations: list[AiRagCitation],
) -> AiChatTurnResponse | None:
    if not req.approved_feedback_hints or req.tool_round_outputs or req.media_context:
        return None

    started = time.perf_counter()
    query_canon, query_tokens = _structural_tokens(req.message, req.reference_date)
    permitted_map = {t.name: t for t in req.permitted_tools}

    best_score = 0.0
    best_hint: AiApprovedFeedbackHint | None = None
    best_parsed: dict[str, Any] | None = None

    for hint in req.approved_feedback_hints:
        parsed = parse_local_hint(hint)
        if not parsed:
            continue
        ex_canon, ex_tokens = _structural_tokens(hint.prompt_example, req.reference_date)
        scope_words = {"week", "month", "year", "vaaram", "maasam"}
        if (query_tokens & scope_words) != (ex_tokens & scope_words):
            continue
        template_args = parsed.get("argumentsTemplate") or {}
        if parsed.get("kind") == "tool_recipe" and any(k in template_args for k in _ENTITY_BOUND_KEYS):
            unseen_tokens = query_tokens - ex_tokens - _SAFE_REL_DATE_TOKENS
            if unseen_tokens:
                continue
        score = _token_similarity(query_canon, query_tokens, ex_canon, ex_tokens)
        if req.message.strip().lower() == hint.prompt_example.strip().lower():
            score = 1.0
        if score > best_score:
            best_score = score
            best_hint = hint
            best_parsed = parsed

    if not best_hint or not best_parsed or best_score < 0.72:
        return None

    elapsed = max(1, int((time.perf_counter() - started) * 1000))
    kind = best_parsed.get("kind")

    if kind == "qa":
        answer = str(best_parsed.get("answer") or "").strip()
        if not answer or best_score < 0.78:
            return None
        return AiChatTurnResponse(
            status="final_answer",
            reply=answer,
            detected_language=lang.detected_language,
            citations=citations,
            usage=AiUsageMetrics(
                provider_key="local-cache",
                model_name="learned-qa",
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                estimated_cost_usd=0.0,
                latency_ms=elapsed,
            ),
        )

    if kind != "tool_recipe":
        return None

    tool_name = str(best_parsed.get("toolName") or "").strip()
    if not tool_name:
        return None

    descriptor = permitted_map.get(tool_name)
    if descriptor is None:
        if best_score >= 0.88:
            return AiChatTurnResponse(
                status="denied",
                reply="You do not have permission to access or perform that action in your company role.",
                detected_language=lang.detected_language,
                citations=[],
                usage=AiUsageMetrics(
                    provider_key="local-cache",
                    model_name="learned-skill",
                    total_tokens=0,
                    estimated_cost_usd=0.0,
                    latency_ms=elapsed,
                ),
            )
        return None

    args = _resolve_recipe_arguments(
        best_parsed.get("argumentsTemplate") or {},
        is_write=descriptor.is_write,
        query_text=req.message,
        example_text=best_hint.prompt_example,
        lang=lang,
        reference_date=req.reference_date,
    )
    if args is None:
        return None

    return AiChatTurnResponse(
        status="tool_calls",
        reply="",
        detected_language=lang.detected_language,
        tool_calls=[AiToolCall(call_id="local_skill_1", tool_name=tool_name, arguments=args)],
        citations=citations,
        usage=AiUsageMetrics(
            provider_key="local-cache",
            model_name="learned-skill",
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            estimated_cost_usd=0.0,
            latency_ms=elapsed,
        ),
    )


def _fmt_inr(value: Any) -> str:
    try:
        num = float(value)
        return f"₹{num:,.2f}"
    except (TypeError, ValueError):
        return str(value)


def _format_single_tool_output(out: AiToolExecutionOutput) -> str:
    try:
        data = json.loads(out.output_json) if out.output_json else {}
    except json.JSONDecodeError:
        return out.output_json or "Done."

    if not out.succeeded:
        if isinstance(data, dict) and data.get("error"):
            return str(data["error"])
        return f"Tool `{out.tool_name}` failed."

    if not isinstance(data, dict):
        return json.dumps(data, ensure_ascii=False)

    parts: list[str] = []
    if "count" in data:
        parts.append(f"Found {data['count']} record(s)")
    if "totalAmount" in data:
        parts.append(f"Total: {_fmt_inr(data['totalAmount'])}")
    elif "totalCollected" in data:
        parts.append(f"Total Collected: {_fmt_inr(data['totalCollected'])}")
    elif "totalPending" in data:
        parts.append(f"Total Pending: {_fmt_inr(data['totalPending'])}")

    header = " | ".join(parts) if parts else f"Live result from `{out.tool_name}`"
    items = data.get("items")
    if isinstance(items, list):
        if len(items) == 0:
            return f"{header}. No matching records found."
        lines = [header + ":"]
        for row in items[:8]:
            if not isinstance(row, dict):
                continue
            label = (
                row.get("title")
                or row.get("vehicleNumber")
                or row.get("jobKey")
                or row.get("name")
                or row.get("driverName")
                or row.get("categoryName")
                or f"#{row.get('id', '')}"
            )
            details: list[str] = []
            for key in ("vehicleNumber", "expenseDate", "jobStartDate", "paymentType", "status", "settlementStatus", "category"):
                if row.get(key):
                    details.append(str(row[key]))
            for money_key in ("amount", "totalAmount", "collectedAmount", "balanceAmount", "pendingAmount"):
                if row.get(money_key) is not None:
                    details.append(_fmt_inr(row[money_key]))
                    break
            if row.get("currentKilometers") is not None:
                details.append(f"{row['currentKilometers']} km/hr")
            lines.append(f"- **{label}**" + (f" ({', '.join(details)})" if details else ""))
        if len(items) > 8:
            lines.append(f"_...and {len(items) - 8} more record(s)._")
        return "\n".join(lines)

    scalar_pairs = [
        f"{k}: {_fmt_inr(v) if 'amount' in k.lower() or 'total' in k.lower() else v}"
        for k, v in data.items()
        if isinstance(v, (str, int, float, bool))
    ]
    return f"{header}\n" + "\n".join(f"- {p}" for p in scalar_pairs[:10])


def format_tool_outputs_locally(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    citations: list[AiRagCitation],
) -> AiChatTurnResponse:
    started = time.perf_counter()
    sections = [_format_single_tool_output(out) for out in req.tool_round_outputs]
    reply = "\n\n".join(s for s in sections if s)
    elapsed = max(1, int((time.perf_counter() - started) * 1000))
    return AiChatTurnResponse(
        status="final_answer",
        reply=reply or "Done.",
        detected_language=lang.detected_language,
        citations=citations,
        usage=AiUsageMetrics(
            provider_key="local-cache",
            model_name="learned-skill",
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            estimated_cost_usd=0.0,
            latency_ms=elapsed,
        ),
    )
