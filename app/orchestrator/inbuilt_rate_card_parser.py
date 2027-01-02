import re
import time

from app.language.normalizer import LanguageAnalysis
from app.orchestrator.local_learner import (
    _extract_non_vehicle_numbers,
    _extract_vehicle_plate,
)
from app.schemas import (
    AiChatTurnRequest,
    AiChatTurnResponse,
    AiRagCitation,
    AiToolCall,
    AiUsageMetrics,
)

_UNIT_KEYWORDS = (
    ("hours", "Hours"), ("hour", "Hours"), ("hourly", "Hours"), ("hrs", "Hours"), ("hr", "Hours"),
    ("kilometers", "Kilometers"), ("kilometer", "Kilometers"), ("kilometres", "Kilometers"), ("kilometre", "Kilometers"), ("kms", "Kilometers"), ("km", "Kilometers"),
    ("days", "Days"), ("day", "Days"), ("daily", "Days"),
    ("acres", "Acre"), ("acre", "Acre"),
    ("trips", "Trip"), ("trip", "Trip"),
    ("loads", "Load"), ("load", "Load"),
    ("tons", "Ton"), ("ton", "Ton"), ("tonnes", "Ton"), ("tonne", "Ton"),
    ("bags", "Bag"), ("bag", "Bag"),
    ("feet", "Feet"), ("foot", "Feet"), ("ft", "Feet"),
    ("fixed", "Fixed"),
)
_UNIT_ALT = r"(?:hours?|hourly|hrs?|kilometers?|kilometres?|kms?|km|days?|daily|acres?|trips?|loads?|tonnes?|tons?|bags?|feet|foot|ft|fixed)"
_NON_UNIT_PHRASES_RE = re.compile(r"\b(?:duck[\s-]*foot|foot[\s-]*(?:pedal|rest|valve|board|step)|square\s+foot)\b", re.IGNORECASE)
_IMPLEMENT_CODE_RE = re.compile(r"\b(IMP-\d{1,6}|EQP-\d{1,6}|IMP\d{2,6}|\d[A-Z]{2}\d{3,5})\b", re.IGNORECASE)
_BARE_IMPL_PHRASE_RE = re.compile(
    r"\b((?:\d{1,2}\s*-?\s*tyne\s+)?(?:rigid\s+|spring(?:\s+loaded)?\s+|hydraulic\s+|duck[\s-]*foot\s+)*(?:rotavator|rotator|cultivator|kalappai|kalapai|disc\s+plough|disc\s+harrow|mb\s+plough|trailer|trolley|leveller|leveler|seed\s+drill|sprayer|ridger|subsoiler))\b",
    re.IGNORECASE,
)
_VEHICLE_TYPE_KEYWORDS = ("tractor", "jcb", "backhoe loader", "lorry", "truck", "tipper", "harvester", "trailer", "car")
_SKIP_PHRASES = {
    "no", "none", "nil", "na", "n/a", "skip", "-", "general", "all", "standard",
    "not need", "not needed", "no need", "not required", "all so not need to enter",
    "vehicle not needed", "vehicle not need", "optional",
}

_RATE_CARD_PROMPT = (
    "To add a new rate card in TRAMS, share any ONE required target + 1 or more rate lines:\n\n"
    "1. **Applies To (any 1 required)**: **Vehicle Type** (Tractor, Lorry, Train), **Vehicle / Asset** (AB12CD3456 or Express 12674), **Implement Category** (Plough Unit, Loader Bucket), or **Implement Asset** (EQP-101)\n"
    "2. **Paired Implement / Vehicle** *(optional — e.g., Tractor + Plough Unit; skip if single target)*\n"
    "3. **Client / Customer Name** *(optional — leave out for General / All Customers)*\n"
    "4. **Rate Lines (1, 2 or more units)**: e.g. `Hours 1000` or `Hours 1000, Acre 1500, Waiting 200`\n\n"
    "Once you share these details, I will show an orange confirmation card to review and save!"
)


def _norm_unit(token: str) -> str | None:
    low = (token or "").strip().lower()
    for kw, canonical in _UNIT_KEYWORDS:
        if low == kw:
            return canonical
    return None


def _split_numbered_segments(text: str) -> list[str]:
    """Splits both newline-separated AND inline '1. ... 2. ... 3. ...' items cleanly."""
    parts = re.split(r"(?:^|\n|\s+)(?=[1-5]\s*[.)]\s+)", (text or "").strip())
    return [re.sub(r"^\s*[1-5]\s*[.)]\s*", "", p).strip() for p in parts if p.strip()]


def _extract_parenthesized_or_value(seg: str, label_re: str) -> str | None:
    cleaned = re.sub(label_re, "", seg, flags=re.IGNORECASE).strip(" :.-")
    m_paren = re.search(r"\(([^)]+)\)", cleaned)
    if m_paren:
        val = m_paren.group(1).strip()
        if val:
            return val
    val = cleaned.strip("() ")
    return val or None


def _extract_implement_code(text: str, veh_plate: str | None = None) -> str | None:
    cleaned = re.sub(re.escape(veh_plate), " ", text or "", flags=re.IGNORECASE) if veh_plate else (text or "")
    for m in _IMPLEMENT_CODE_RE.finditer(cleaned):
        code = m.group(1).upper()
        if code.startswith("JOB-"):
            continue
        if veh_plate and re.sub(r"[\s-]+", "", code) == re.sub(r"[\s-]+", "", veh_plate.upper()):
            continue
        return code
    return None


def _extract_multi_rate_lines(text: str, veh_plate: str | None) -> tuple[list[dict[str, object]], float | int | None, str]:
    cleaned = re.sub(re.escape(veh_plate), " ", text or "", flags=re.IGNORECASE) if veh_plate else (text or "")
    # Mask non-unit phrases like "Duck Foot" so "foot" never becomes unitType="Feet"
    unit_scan = _NON_UNIT_PHRASES_RE.sub(lambda m: " " * len(m.group(0)), cleaned)
    waiting_val: float | int | None = None
    wait_m = re.search(
        r"\bwaiting(?:\s*charge)?(?:\s*/?\s*(?:hr|hour))?\s*[-:=]?\s*(?:rs\.?|inr|₹)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)\b",
        unit_scan,
        re.IGNORECASE,
    )
    if wait_m:
        w = float(wait_m.group(1).replace(",", ""))
        if w > 0:
            waiting_val = int(w) if w.is_integer() else w
        unit_scan = unit_scan[:wait_m.start()] + " " + unit_scan[wait_m.end():]
        cleaned = cleaned[:wait_m.start()] + " " + cleaned[wait_m.end():]

    lines: list[dict[str, object]] = []
    consumed_spans: list[tuple[int, int]] = []
    seen_units: set[str] = set()

    # Pattern 1 (check first for explicit slash/per rates like "rs 900 / 1 hr", "₹1500/acre", "1800 / 2 hrs")
    p_num_first = re.compile(
        rf"(?:rs\.?|inr|₹)?\s*(\d+(?:,\d{{3}})*(?:\.\d+)?)\s*(?:rs\.?|inr|₹)?\s*(?:per|/|for)\s*(?:(\d+(?:\.\d+)?)\s*)?({_UNIT_ALT})\b",
        re.IGNORECASE,
    )
    for m in p_num_first.finditer(unit_scan):
        raw_val = float(m.group(1).replace(",", ""))
        denom = float(m.group(2)) if m.group(2) else 1.0
        val = raw_val / denom if denom > 0 else raw_val
        u = _norm_unit(m.group(3))
        if u and val > 0 and u not in seen_units:
            seen_units.add(u)
            lines.append({"unitType": u, "ratePerUnit": int(val) if val.is_integer() else round(val, 2)})
            consumed_spans.append((m.start(), m.end()))

    # Pattern 2 (tight unit-first connector — never bridges across unrelated sentences!)
    p_unit_first = re.compile(
        rf"\b({_UNIT_ALT})\b(?:\s*(?:rate(?:\s+per\s+unit)?|charge|price|is|in|inr|rs\.?|₹|[-:=(/])){{0,4}}\s*(\d+(?:,\d{{3}})*(?:\.\d+)?)\b",
        re.IGNORECASE,
    )
    for m in p_unit_first.finditer(unit_scan):
        if any(not (m.end() <= s or m.start() >= e) for s, e in consumed_spans):
            continue
        u = _norm_unit(m.group(1))
        val = float(m.group(2).replace(",", ""))
        if u and val > 0 and u not in seen_units:
            seen_units.add(u)
            lines.append({"unitType": u, "ratePerUnit": int(val) if val.is_integer() else val})
            consumed_spans.append((m.start(), m.end()))

    # Strip matched rate spans for cleaner targetQuery extraction
    leftover = cleaned
    for s, e in sorted(consumed_spans, reverse=True):
        if e <= len(leftover):
            leftover = leftover[:s] + " " + leftover[e:]

    # Pattern 3: Separate numbered "Unit Type (Hours)" + "Rate per Unit (in INR 1000)"
    if not lines:
        u_m = re.search(rf"\b({_UNIT_ALT})\b", unit_scan, re.IGNORECASE)
        r_m = re.search(
            r"(?:rate(?:\s+per\s+unit)?\s*(?:in\s*(?:rs\.?|inr|₹)|is|=|:|-)?\s*(?:rs\.?|inr|₹)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)|(?:rs\.?|inr|₹)\s*(\d+(?:,\d{3})*(?:\.\d+)?))",
            unit_scan,
            re.IGNORECASE,
        )
        if u_m and r_m:
            u = _norm_unit(u_m.group(1))
            val = float((r_m.group(1) or r_m.group(2)).replace(",", ""))
            if u and val > 0:
                lines.append({"unitType": u, "ratePerUnit": int(val) if val.is_integer() else val})
                leftover = re.sub(re.escape(r_m.group(0)), " ", leftover, count=1)
                leftover = re.sub(rf"\b{re.escape(u_m.group(1))}\b", " ", leftover, count=1, flags=re.IGNORECASE)

    return lines, waiting_val, leftover


def _extract_implement_phrase(text: str, veh_plate: str | None = None) -> str | None:
    cleaned = re.sub(re.escape(veh_plate), " ", text or "", flags=re.IGNORECASE) if veh_plate else (text or "")
    patterns = (
        r"implement\s*(?:category|master|name)?\s*[:=-]\s*([A-Za-z0-9\-]+(?:\s+[A-Za-z0-9\-]+){0,3}?)(?=\s+\b(?:and|for|with|client|customer|unit|hour|hours|day|days|km|acre|trip|rate)\b|[,;\n]|$)",
        r"implement\s+(?:category|master|asset)\s*\(([^)]+)\)",
        r"([A-Za-z0-9\-]+(?:\s+[A-Za-z0-9\-]+){0,3})\s+implement\s+(?:category|master|type|asset)\b",
        r"([A-Za-z0-9\-]+(?:\s+[A-Za-z0-9\-]+){0,3})\s+implement\b",
    )
    skip_words = {"no", "none", "general", "skip", "and", "or", "the", "a", "an", "for", "with", "category", "master", "asset"}
    for pat in patterns:
        m = re.search(pat, cleaned, re.IGNORECASE)
        if m:
            seg = re.split(r"(?:\b(?:and|with|for)\b|[,;:])", m.group(1), flags=re.IGNORECASE)[-1]
            cand = re.sub(r"\s+", " ", seg).strip(" .,-:()")
            if cand and cand.lower() not in skip_words:
                return cand
    return None


def _extract_unlabeled_target(leftover: str) -> str | None:
    cleaned = re.sub(
        r"\b(?:add|create|new|set|setup|save|insert|podu|pannu|make|the|a|an|for|of|with|and|or|to|in|on|is|rate\s+cards?|rate\s+per\s+unit|unit\s+type|rates?|card|inr|rs\.?|charges?|price|vehicle\s*(?:number|no|model)?|model|optional|general|waiting)\b",
        " ",
        leftover,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[()\[\]{}:,;₹/\-]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned or cleaned.lower() in _SKIP_PHRASES or cleaned.isdigit():
        return None
    return cleaned


def _parse_single_turn_rate_args(text: str) -> tuple[dict[str, object], list[dict[str, object]]]:
    veh_plate = _extract_vehicle_plate(text)
    rate_lines, waiting_val, leftover = _extract_multi_rate_lines(text, veh_plate)
    args: dict[str, object] = {}

    if veh_plate:
        args["vehicleNumber"] = veh_plate

    segments = _split_numbered_segments(text)
    if len(segments) >= 2:
        for seg in segments:
            low = seg.lower()
            seg_plate = _extract_vehicle_plate(seg)
            if "unit type" in low or "rate per unit" in low or "billing rate" in low:
                continue
            if "implement category" in low or "implement master" in low:
                val = _extract_parenthesized_or_value(seg, r"\bimplement\s*(?:category|master)\b")
                if val and val.lower() not in _SKIP_PHRASES:
                    args["implementCategory"] = val
            elif "implement" in low:
                val = _extract_parenthesized_or_value(seg, r"\bimplement\s*(?:asset|name)?\b")
                if val and val.lower() not in _SKIP_PHRASES:
                    args["implementName"] = val
            elif "vehicle type" in low:
                val = _extract_parenthesized_or_value(seg, r"\bvehicle\s*type\b")
                if val and val.lower() not in _SKIP_PHRASES:
                    args["vehicleTypeName"] = val
            elif "vehicle" in low or "model" in low:
                if any(sp in low for sp in ("not need", "no need", "skip", "none")):
                    continue
                val = seg_plate or _extract_parenthesized_or_value(seg, r"\bvehicle\s*(?:/\s*model|number|no)?\b")
                if val and val.lower() not in _SKIP_PHRASES:
                    if val.lower() in _VEHICLE_TYPE_KEYWORDS:
                        args["vehicleTypeName"] = val.upper() if val.lower() == "jcb" else val.title()
                    else:
                        args["vehicleNumber"] = val
            elif "client" in low or "customer" in low:
                val = _extract_parenthesized_or_value(seg, r"\b(?:client|customer)\s*(?:/\s*customer|name)?\b")
                if val and val.lower() not in _SKIP_PHRASES:
                    args["customerName"] = val
    else:
        for vt in _VEHICLE_TYPE_KEYWORDS:
            if re.search(rf"\b{re.escape(vt)}\b", text, re.IGNORECASE):
                args["vehicleTypeName"] = vt.upper() if vt == "jcb" else vt.title()
                break

        imp_code = _extract_implement_code(text, veh_plate)
        if imp_code:
            args["implementName"] = imp_code
        else:
            impl_phrase = _extract_implement_phrase(text, veh_plate)
            if impl_phrase:
                if re.match(r"^[A-Z0-9]{2,5}-?\d+$", impl_phrase, re.IGNORECASE):
                    args["implementName"] = impl_phrase.upper()
                else:
                    args["implementCategory"] = impl_phrase
            else:
                bare_impl = _BARE_IMPL_PHRASE_RE.search(leftover)
                if bare_impl and not re.search(r"\brate\s+cards?\b", text, re.IGNORECASE):
                    bare_val = re.sub(r"\s+", " ", bare_impl.group(1)).strip()
                    unlabeled = _extract_unlabeled_target(leftover)
                    # Do not truncate unlabeled targets like "5 kalappai" to just "kalappai"
                    if not (unlabeled and len(unlabeled) > len(bare_val) and unlabeled.lower().endswith(bare_val.lower())):
                        args["implementName"] = bare_val

        cust_match = re.search(
            r"(?:client|customer)(?:\s+name)?\s*[:=-]\s*([A-Za-z0-9 ._-]{2,40})|\bfor\s+(?:client|customer)\s+([A-Za-z0-9 ._-]{2,40})",
            text,
            re.IGNORECASE,
        )
        if cust_match:
            cust = (cust_match.group(1) or cust_match.group(2) or "").strip()
            if cust and cust.lower() not in _SKIP_PHRASES:
                args["customerName"] = cust
                leftover = leftover.replace(cust_match.group(0), " ")

        # Extract unlabeled target if no explicit target matched (e.g., "add the rate card 5 kalappai ( hour -rs 1000)")
        if not any(k in args for k in ("vehicleNumber", "vehicleTypeName", "implementCategory", "implementName")):
            target_q = _extract_unlabeled_target(leftover)
            if target_q:
                args["targetQuery"] = target_q

    if waiting_val is not None:
        args["waitingChargePerHour"] = waiting_val
    return args, rate_lines


_CREATE_RATE_VERBS = {
    "add", "create", "new", "set", "setup", "save", "insert", "podu", "pannu",
    "make", "update", "change", "edit",
}
_READ_RATE_WORDS = {
    "list", "show", "view", "get", "search", "find", "display", "check",
    "give", "detail", "details", "info", "match", "matched", "any",
    "existing", "available", "which", "what", "have", "has",
    "irukka", "iruku", "enna", "sollu", "kaattu", "kaattunga", "paaru",
}


def try_resolve_rate_card_entry(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    citations: list[AiRagCitation],
    words: set[str],
    permitted: set[str],
    started: float,
    ctx_veh_plate: str | None = None,
) -> AiChatTurnResponse | None:
    if "create_rate_card" not in permitted:
        return None
    if words & {"expense", "diesel", "petrol", "fuel", "toll", "maintenance", "service", "salary", "bata", "payout", "job", "jobs", "payment"}:
        return None

    text = req.message or ""
    low = text.lower()
    rate_lines, waiting_val, _ = _extract_multi_rate_lines(text, _extract_vehicle_plate(text))
    last_assistant = next((m.content.lower() for m in reversed(req.history) if m.role == "assistant"), "")
    recent_history_txt = " ".join(m.content.lower() for m in req.history[-4:])
    in_create_flow = (
        "to add a new rate card in trams" in last_assistant
        or "no vehicle found matching" in last_assistant
        or ("to add a new rate card in trams" in recent_history_txt and ("not need" in low or "no need" in low or "vehicle / model" in low))
    )

    is_rate_card_phrase = "rate" in words and ("card" in words or "cards" in words)
    has_create_verb = bool(words & _CREATE_RATE_VERBS)
    has_read_cue = bool(words & _READ_RATE_WORDS) or "?" in text

    # Read / lookup requests (e.g., "TN36AZ5470 rate card", "TN36AZ5470 rate card have give that details", "rate card list")
    # must route to search_rate_cards rather than starting the rate-card creation wizard.
    if is_rate_card_phrase and not rate_lines and waiting_val is None and not has_create_verb:
        return None
    if has_read_cue and not has_create_verb and not rate_lines and waiting_val is None:
        return None

    has_currency_per_unit = bool(
        re.search(
            rf"(?:rs\.?|inr|₹)\s*\d+(?:,\d{{3}})*(?:\.\d+)?\s*(?:/|per)\s*(?:\d+(?:\.\d+)?\s*)?{_UNIT_ALT}\b",
            text,
            re.IGNORECASE,
        )
    )
    is_explicit_rate_spec = bool(
        ("rate" in words or len(rate_lines) >= 2 or has_currency_per_unit)
        and rate_lines
        and (
            _extract_vehicle_plate(text)
            or _extract_implement_code(text)
            or _extract_implement_phrase(text)
            or _BARE_IMPL_PHRASE_RE.search(text)
            or (words & set(_VEHICLE_TYPE_KEYWORDS))
            or "implement" in words
            or "kalappai" in words
            or "rotator" in words
            or "rate" in words
        )
    )

    if not ((is_rate_card_phrase and (has_create_verb or bool(rate_lines) or waiting_val is not None)) or is_explicit_rate_spec or in_create_flow):
        return None

    # Handle explicit "vehicle not needed" / "only implement" after failed turn or merge history context cleanly
    if in_create_flow and ("not need" in low or "no need" in low or "skip" in low) and not rate_lines:
        prev_users = [m.content for m in reversed(req.history) if m.role == "user"]
        combined_text = " ".join(reversed(prev_users[:2]))
        args, rate_lines = _parse_single_turn_rate_args(combined_text)
        args.pop("vehicleNumber", None)
        args.pop("vehicleTypeName", None)
    else:
        args, rate_lines = _parse_single_turn_rate_args(text)
        if in_create_flow and not rate_lines:
            # Merge rate/target from previous user turn if user only supplied the missing part in follow-up
            prev_users = [m.content for m in reversed(req.history) if m.role == "user"]
            if prev_users:
                prev_args, prev_lines = _parse_single_turn_rate_args(prev_users[0])
                for k, v in prev_args.items():
                    args.setdefault(k, v)
                if prev_lines:
                    rate_lines = prev_lines

    if waiting_val is not None:
        args["waitingChargePerHour"] = waiting_val
    if ctx_veh_plate and not any(k in args for k in ("vehicleNumber", "vehicleTypeName", "implementCategory", "implementName")):
        args["vehicleNumber"] = ctx_veh_plate
        args.pop("targetQuery", None)

    has_target = any(k in args for k in ("targetQuery", "vehicleNumber", "vehicleTypeName", "implementCategory", "implementName"))
    if has_target and rate_lines:
        args["unitType"] = rate_lines[0]["unitType"]
        args["ratePerUnit"] = rate_lines[0]["ratePerUnit"]
        if len(rate_lines) > 1:
            args["rateItems"] = rate_lines
        elapsed = max(1, int((time.perf_counter() - started) * 1000))
        return AiChatTurnResponse(
            status="tool_calls",
            reply="",
            detected_language=lang.detected_language,
            tool_calls=[AiToolCall(call_id="local_inbuilt_1", tool_name="create_rate_card", arguments=args)],
            citations=[],
            usage=AiUsageMetrics(
                provider_key="local-inbuilt",
                model_name="trams-inbuilt-nlp",
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                estimated_cost_usd=0.0,
                latency_ms=elapsed,
            ),
        )

    elapsed = max(1, int((time.perf_counter() - started) * 1000))
    return AiChatTurnResponse(
        status="clarification",
        reply=_RATE_CARD_PROMPT,
        detected_language=lang.detected_language,
        normalized_query_hint=lang.normalized_english_hint,
        citations=[],
        usage=AiUsageMetrics(
            provider_key="local-inbuilt",
            model_name="trams-inbuilt-nlp",
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            estimated_cost_usd=0.0,
            latency_ms=elapsed,
        ),
    )
