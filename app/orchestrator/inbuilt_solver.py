from datetime import date, timedelta
import re
import time

from app.language.normalizer import LanguageAnalysis
from app.orchestrator.inbuilt_write_parsers import try_resolve_inbuilt_writes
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

_WRITE_EXCLUDES = {
    "add", "create", "insert", "podu", "entry", "save", "new",
    "update", "edit", "change", "maathu", "modify", "set",
    "delete", "remove", "cancel", "clear", "vs", "compare",
}


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", (text or "").lower()))


def _resolve_date_range(lang: LanguageAnalysis, reference_date: str, words: set[str]) -> dict[str, str]:
    rel = {
        entry.split("=", 1)[0].strip().lower(): entry.split("=", 1)[1].strip()
        for entry in lang.resolved_dates
        if "=" in entry
    }
    target = rel.get("yesterday") or rel.get("today")
    if target:
        return {"fromDate": target, "toDate": target}

    try:
        ref = date.fromisoformat(reference_date)
    except ValueError:
        return {}

    if words & {"week", "vaaram"}:
        return {"fromDate": (ref - timedelta(days=6)).isoformat(), "toDate": ref.isoformat()}
    if words & {"month", "maasam"}:
        return {"fromDate": ref.replace(day=1).isoformat(), "toDate": ref.isoformat()}
    return {}


def _ok_tool(
    tool_name: str,
    args: dict[str, object],
    lang: LanguageAnalysis,
    citations: list[AiRagCitation],
    started: float,
) -> AiChatTurnResponse:
    elapsed = max(1, int((time.perf_counter() - started) * 1000))
    return AiChatTurnResponse(
        status="tool_calls",
        reply="",
        detected_language=lang.detected_language,
        tool_calls=[AiToolCall(call_id="local_inbuilt_1", tool_name=tool_name, arguments=args)],
        citations=citations,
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
_VEHICLE_TYPE_KEYWORDS = ("tractor", "jcb", "backhoe loader", "lorry", "truck", "tipper", "harvester", "car")
_RATE_CARD_PROMPT = (
    "To add a new rate card in TRAMS, please provide:\n\n"
    "1. **Vehicle / Model** (e.g., Swaraj Nova TN36AB8461 or Tractor)\n"
    "2. **Implement / Implement Category** *(if applicable — e.g., kalappai, Rotator, IMP-0001; skip if none)*\n"
    "3. **Client / Customer Name** *(if specific to a client, or leave as General)*\n"
    "4. **Unit Type** *(Hours, Days, Kilometers, Acre, Trip, Load, Ton, Bag, Feet, Fixed)*\n"
    "5. **Rate per Unit** *(in INR, e.g., 1000)*\n\n"
    "Once you share these details, I will show an orange confirmation card to review and save!"
)


def _detect_unit_type(words: set[str], text: str) -> str | None:
    low = (text or "").lower()
    for token, canonical in _UNIT_KEYWORDS:
        if token in words or re.search(rf"\b{re.escape(token)}\b", low):
            return canonical
    return None


def _extract_rate_value(text: str, veh_plate: str | None, fallback_nums: list[float]) -> float | int | None:
    cleaned = re.sub(re.escape(veh_plate), " ", text or "", flags=re.IGNORECASE) if veh_plate else (text or "")
    for pat in (
        r"(?:rate(?:\s+per\s+unit)?|charge|price|amount)\s*(?:is|=|:|-)?\s*(?:rs\.?|inr|₹)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)",
        r"(?:rs\.?|inr|₹)\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:per|/)?",
        r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:rs|inr|₹)?\s*(?:per|/)\s*(?:hour|hr|day|km|acre|trip|load|ton|bag|feet)",
    ):
        m = re.search(pat, cleaned, re.IGNORECASE)
        if m:
            val = float(m.group(1).replace(",", ""))
            if val > 0:
                return int(val) if val.is_integer() else val
    positive = [n for n in fallback_nums if float(n) > 0]
    return positive[-1] if positive else None


def _extract_implement_phrase(text: str, veh_plate: str | None = None) -> str | None:
    cleaned = re.sub(re.escape(veh_plate), " ", text or "", flags=re.IGNORECASE) if veh_plate else (text or "")
    patterns = (
        r"implement\s*(?:category|master|name)?\s*[:=-]\s*([A-Za-z0-9\-]+(?:\s+[A-Za-z0-9\-]+){0,3}?)(?=\s+\b(?:and|for|with|client|customer|unit|hour|hours|day|days|km|acre|trip|rate)\b|[,;\n]|$)",
        r"([A-Za-z0-9\-]+(?:\s+[A-Za-z0-9\-]+){0,3})\s+implement\s+(?:category|master|type)\b",
        r"([A-Za-z0-9\-]+(?:\s+[A-Za-z0-9\-]+){0,3})\s+implement\b",
    )
    skip_words = {"no", "none", "general", "skip", "and", "or", "the", "a", "an", "for", "with", "category", "master", "asset"}
    for pat in patterns:
        m = re.search(pat, cleaned, re.IGNORECASE)
        if m:
            raw = m.group(1)
            seg = re.split(r"(?:\b(?:and|with|for)\b|[,;:])", raw, flags=re.IGNORECASE)[-1]
            cand = re.sub(r"\s+", " ", seg).strip(" .,-:")
            if cand and cand.lower() not in skip_words:
                return cand
    return None


def _try_resolve_rate_card_entry(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    citations: list[AiRagCitation],
    words: set[str],
    veh_plate: str | None,
    nums: list[float],
    permitted: set[str],
    started: float,
) -> AiChatTurnResponse | None:
    if "create_rate_card" not in permitted:
        return None
    if words & {"expense", "diesel", "petrol", "fuel", "toll", "maintenance", "service", "salary", "bata", "payout", "job", "jobs", "payment"}:
        return None

    text = req.message or ""
    unit_type = _detect_unit_type(words, text)
    rate_val = _extract_rate_value(text, veh_plate, nums)
    impl_phrase = _extract_implement_phrase(text, veh_plate)
    last_assistant = next((m.content.lower() for m in reversed(req.history) if m.role == "assistant"), "")
    has_structured_answer = bool(re.search(r"(?:^|\n)\s*[1-5][.)]\s*", text)) or bool(
        unit_type and rate_val and (veh_plate or impl_phrase or "\n" in text or "," in text)
    )
    answering_rate_prompt = "rate card" in last_assistant and has_structured_answer
    is_rate_card_phrase = "rate" in words and "card" in words
    is_read_query = bool(words & {"list", "show", "view", "get", "search", "find", "display"}) and not (
        words & {"add", "create", "new", "set", "setup", "save", "insert", "podu", "entry", "make"} or (unit_type and rate_val)
    )
    if is_read_query:
        return None

    is_explicit_rate_spec = bool(
        "rate" in words
        and unit_type
        and rate_val
        and (veh_plate or impl_phrase or (words & set(_VEHICLE_TYPE_KEYWORDS)) or "implement" in words or "vehicle" in words)
    )
    if not (is_rate_card_phrase or is_explicit_rate_spec or answering_rate_prompt):
        return None

    args: dict[str, object] = {}
    if veh_plate:
        args["vehicleNumber"] = veh_plate

    for vt in _VEHICLE_TYPE_KEYWORDS:
        if re.search(rf"\b{re.escape(vt)}\b", text, re.IGNORECASE):
            args["vehicleTypeName"] = vt.upper() if vt == "jcb" else vt.title()
            break

    if impl_phrase:
        if re.match(r"^[A-Z]{2,5}-?\d+$", impl_phrase, re.IGNORECASE):
            args["implementName"] = impl_phrase
        else:
            args["implementCategory"] = impl_phrase

    if answering_rate_prompt:
        lines = [re.sub(r"^\s*[1-5][.)]\s*", "", ln).strip() for ln in text.splitlines() if ln.strip()]
        for idx, ln in enumerate(lines):
            low = ln.lower()
            ln_unit = _detect_unit_type(_word_set(ln), ln)
            ln_plate = _extract_vehicle_plate(ln)
            ln_nums = _extract_non_vehicle_numbers(ln)
            if ln_plate:
                args["vehicleNumber"] = ln_plate
            elif idx == 0 and "vehicleNumber" not in args and low not in {"none", "skip", "-"}:
                args["vehicleNumber"] = ln
            elif ln_unit and not unit_type:
                unit_type = ln_unit
            elif idx in (1, 2) and not ln_unit and ln_nums == [] and low not in {"general", "all", "standard", "none", "skip", "-", "na", "n/a"}:
                if "implement" in low or (len(lines) >= 5 and idx == 1):
                    args.setdefault("implementCategory", ln)
                else:
                    args.setdefault("customerName", ln)
            if ln_nums and not rate_val:
                rate_val = ln_nums[-1]
    else:
        cust_match = re.search(
            r"(?:client|customer)(?:\s+name)?\s*[:=-]\s*([A-Za-z0-9 ._-]{2,40})|\bfor\s+(?:client|customer)\s+([A-Za-z0-9 ._-]{2,40})",
            text,
            re.IGNORECASE,
        )
        if cust_match:
            cust = (cust_match.group(1) or cust_match.group(2) or "").strip()
            if cust and cust.lower() not in {"general", "all", "standard", "none"}:
                args["customerName"] = cust

    has_target = any(k in args for k in ("vehicleNumber", "vehicleTypeName", "implementCategory", "implementName"))
    if has_target and unit_type and rate_val:
        args["unitType"] = unit_type
        args["ratePerUnit"] = rate_val
        return _ok_tool("create_rate_card", args, lang, citations, started)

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


def try_resolve_inbuilt(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    citations: list[AiRagCitation],
) -> AiChatTurnResponse | None:
    """Zero-token built-in deterministic intent + RAG router safe for Render hosting (no Ollama needed)."""
    if req.tool_round_outputs or req.media_context or not req.permitted_tools:
        return None

    pref = (req.preferred_provider or "").strip().lower()
    if pref not in {"", "auto", "local", "local-inbuilt"}:
        return None

    started = time.perf_counter()
    permitted = {t.name for t in req.permitted_tools}
    words = _word_set(f"{lang.normalized_english_hint} {req.message}")
    if words & {"year", "quarter", "annual", "custom", "between"}:
        return None
    veh_plate = _extract_vehicle_plate(req.message)
    nums = _extract_non_vehicle_numbers(req.message)
    date_args = _resolve_date_range(lang, req.reference_date, words)

    # 0. Rate Card creation (single-line, Tractor+Implement, or numbered answers) before _WRITE_EXCLUDES
    rate_card_res = _try_resolve_rate_card_entry(req, lang, citations, words, veh_plate, nums, permitted, started)
    if rate_card_res is not None:
        return rate_card_res

    # 1. Explicit meter update (non-destructive, still creates .NET preview & confirm token)
    if (
        words & {"meter", "odometer", "reading"}
        and words & {"update", "set", "entry", "log"}
        and not (words & {"maintenance", "oil", "service", "delete", "remove"})
        and veh_plate
        and len(nums) == 1
        and float(nums[0]) > 0
        and "update_vehicle_meter_reading" in permitted
    ):
        return _ok_tool(
            "update_vehicle_meter_reading",
            {"vehicleNumber": veh_plate, "readingValue": nums[0]},
            lang,
            citations,
            started,
        )

    # 2. Deterministic entries for User (Client/Driver/Loader), Salary Config/Payout, Payment, and Expense
    inbuilt_write_res = try_resolve_inbuilt_writes(req, lang, words, veh_plate, nums, date_args, permitted, started)
    if inbuilt_write_res is not None:
        return inbuilt_write_res

    # All remaining built-in intents are READ-ONLY queries; abort if write/comparison intent present
    if words & _WRITE_EXCLUDES:
        return None

    # 3a. Organizations / Tenants & Access Roles / Users by Role (Owner, Driver, Client, Loader/Unloader, Operator, Helper, Conductor)
    role_keywords = {
        "owner": "Owner",
        "owners": "Owner",
        "loading": "Loader",
        "unloading": "Loader",
        "loader": "Loader",
        "unloader": "Loader",
        "operator": "Operator",
        "operators": "Operator",
        "helper": "Helper",
        "helpers": "Helper",
        "conductor": "Conductor",
        "conductors": "Conductor",
        "client": "Client",
        "clients": "Client",
        "customer": "Client",
        "customers": "Client",
        "developer": "Developer",
        "driver": "Driver",
        "drivers": "Driver",
    }
    matched_role = next((role_val for kw, role_val in role_keywords.items() if kw in words), None)

    domain_conflict_words = {
        "expense", "expenses", "job", "jobs", "vehicle", "vehicles", "tractor", "lorry",
        "implement", "implements", "maintenance", "service", "payment", "payments",
        "rate", "salary", "wage", "wages", "bata", "payout", "unsettled", "pending",
        "payroll", "report", "bank", "audit", "login", "error", "config", "configs",
        "user", "users", "staff", *role_keywords.keys(),
    }
    if words & {"organization", "organizations", "org", "tenant", "tenants", "company", "companies"} and not (words & domain_conflict_words):
        if "search_organizations" in permitted:
            return _ok_tool("search_organizations", {}, lang, citations, started)

    role_collision_words = {
        "unsettled", "pending", "salary", "wage", "wages", "bata", "payout", "payroll",
        "report", "config", "configs", "rule", "rules", "job", "jobs", "expense",
        "expenses", "maintenance", "service", "payment", "payments", "expiring", "expiry", "license", "licence",
    }
    if matched_role and not (words & role_collision_words) and (
        words & {"role", "roles", "user", "users", "list", "show", "all", "members", "staff", "get", "check", "find"}
        or matched_role in {"Owner", "Loader", "Operator", "Helper", "Conductor", "Developer"}
    ):
        if matched_role == "Driver" and "search_drivers" in permitted and "role" not in words and "user" not in words:
            return _ok_tool("search_drivers", {}, lang, citations, started)
        if matched_role == "Client" and "search_customers" in permitted and "role" not in words and "user" not in words:
            return _ok_tool("search_customers", {}, lang, citations, started)
        if "search_users" in permitted:
            return _ok_tool("search_users", {"roleName": matched_role}, lang, citations, started)
        if matched_role == "Driver" and "search_drivers" in permitted:
            return _ok_tool("search_drivers", {}, lang, citations, started)
        if matched_role == "Client" and "search_customers" in permitted:
            return _ok_tool("search_customers", {}, lang, citations, started)

    if words & {"user", "users", "staff"} and words & {"list", "show", "all", "search"} and "search_users" in permitted:
        return _ok_tool("search_users", {}, lang, citations, started)

    if words & {"role", "roles"} and not matched_role and words & {"list", "show", "all"} and "search_roles" in permitted:
        return _ok_tool("search_roles", {}, lang, citations, started)

    # 3b. Operations / Financial / Vehicle Master lookups
    if words & {"rate"} and words & {"card", "cards"} and "search_rate_cards" in permitted:
        return _ok_tool("search_rate_cards", {}, lang, citations, started)
    if words & {"waiting"} and words & {"charge", "charges"} and "search_waiting_charges" in permitted:
        return _ok_tool("search_waiting_charges", {}, lang, citations, started)
    if words & {"salary"} and words & {"config", "configs", "rule", "rules"} and "search_salary_configs" in permitted:
        return _ok_tool("search_salary_configs", {}, lang, citations, started)
    if (words & {"tally", "tallies", "payout", "payouts"}) and not (words & {"unsettled", "pending"}) and "search_payroll_tallies" in permitted:
        return _ok_tool("search_payroll_tallies", {}, lang, citations, started)
    if words & {"bank"} and words & {"account", "accounts"} and "search_bank_accounts" in permitted:
        return _ok_tool("search_bank_accounts", {}, lang, citations, started)
    if "search_vehicle_masters" in permitted:
        if words & {"category", "categories"} and words & {"vehicle", "vehicles"}:
            return _ok_tool("search_vehicle_masters", {"masterType": "categories"}, lang, citations, started)
        if words & {"brand", "brands"} and words & {"vehicle", "vehicles"}:
            return _ok_tool("search_vehicle_masters", {"masterType": "brands"}, lang, citations, started)
        if words & {"fuel"} and words & {"type", "types"}:
            return _ok_tool("search_vehicle_masters", {"masterType": "fuel_types"}, lang, citations, started)
        if words & {"vehicle"} and words & {"type", "types"}:
            return _ok_tool("search_vehicle_masters", {"masterType": "types"}, lang, citations, started)
    if "search_system_logs" in permitted:
        if words & {"login"} and words & {"history", "log", "logs"}:
            return _ok_tool("search_system_logs", {"logType": "login_history"}, lang, citations, started)
        if words & {"data"} and words & {"audit", "audits"}:
            return _ok_tool("search_system_logs", {"logType": "data_audits"}, lang, citations, started)
        if words & {"error"} and words & {"log", "logs"}:
            return _ok_tool("search_system_logs", {"logType": "error_logs"}, lang, citations, started)

    # 3c. Expense search / summary
    if words & {"expense", "expenses", "selavu", "kharch", "kharcha"}:
        if words & {"summary", "breakdown"} and "get_expense_summary" in permitted:
            args = dict(date_args)
            if veh_plate:
                args["query"] = veh_plate
            return _ok_tool("get_expense_summary", args, lang, citations, started)
        if "search_expenses" in permitted:
            args = dict(date_args)
            if veh_plate:
                args["query"] = veh_plate
            elif "diesel" in words:
                args["query"] = "diesel"
            elif "toll" in words:
                args["query"] = "toll"
            return _ok_tool("search_expenses", args, lang, citations, started)

    # 4. Unsettled crew wages / driver list
    if words & {"unsettled", "pending"} and words & {"crew", "salary", "wage", "wages", "bata", "payout"}:
        if "get_unsettled_crew" in permitted:
            return _ok_tool("get_unsettled_crew", {}, lang, citations, started)

    if words & {"driver", "drivers"} and words & {"list", "show", "search", "expiring", "expiry", "license", "licence"}:
        if "search_drivers" in permitted:
            return _ok_tool("search_drivers", {}, lang, citations, started)

    # 5. Vehicle / Implement lookup
    if (words & {"vehicle", "vehicles", "tractor", "lorry", "truck", "jcb", "fleet"}) and not (words & {"job", "jobs", "maintenance", "service"}):
        if "search_vehicles" in permitted and (
            veh_plate
            or words & {"list", "show", "search", "find", "status", "km", "hours", "detail", "details", "registered", "all", "current", "check", "available", "what", "my"}
        ):
            return _ok_tool("search_vehicles", {"query": veh_plate or ""}, lang, citations, started)

    if words & {"implement", "implements", "implementation"} and "search_implements" in permitted:
        if words & {"master", "masters"}:
            return _ok_tool("search_implements", {"kind": "masters"}, lang, citations, started)
        return _ok_tool("search_implements", {}, lang, citations, started)

    # 6. Rental Jobs lookup
    if words & {"job", "jobs"} and not (words & {"payment", "payments"}) and "search_jobs" in permitted:
        args = dict(date_args)
        if veh_plate:
            args["query"] = veh_plate
        return _ok_tool("search_jobs", args, lang, citations, started)

    # 7. Maintenance records
    if words & {"maintenance", "service"} and words & {"history", "records", "list", "last", "due", "check"}:
        if "get_maintenance_records" in permitted:
            args = dict(date_args)
            if veh_plate:
                args["query"] = veh_plate
            return _ok_tool("get_maintenance_records", args, lang, citations, started)

    # 8. Dashboard / Reports summary
    if "dashboard" in words and words & {"summary", "report", "metrics", "overview", "kpi"} and "get_reports_summary" in permitted:
        return _ok_tool("get_reports_summary", {"reportType": "dashboard"}, lang, citations, started)
    if "payroll" in words and "report" in words and "get_reports_summary" in permitted:
        return _ok_tool("get_reports_summary", {"reportType": "driver_payroll"}, lang, citations, started)
    if "utilization" in words and "report" in words and "get_reports_summary" in permitted:
        return _ok_tool("get_reports_summary", {"reportType": "vehicle_utilization"}, lang, citations, started)

    # 9. Non-DB approved RAG How-To FAQ answer (zero cloud tokens)
    if (
        citations
        and citations[0].score >= 0.45
        and words & {"how", "what", "explain", "guide", "steps", "epdi"}
        and not (words & {"expense", "salary", "payout", "balance", "yesterday", "today", "vehicle", "driver"})
        and not veh_plate
    ):
        elapsed = max(1, int((time.perf_counter() - started) * 1000))
        top_snippets = "\n\n".join(
            f"**{c.source_file} · {c.section}**\n{c.snippet[:450]}"
            for c in citations[:2]
        )
        return AiChatTurnResponse(
            status="final_answer",
            reply=top_snippets,
            detected_language=lang.detected_language,
            citations=citations,
            usage=AiUsageMetrics(
                provider_key="local-inbuilt",
                model_name="trams-inbuilt-rag",
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                estimated_cost_usd=0.0,
                latency_ms=elapsed,
            ),
        )

    return None
