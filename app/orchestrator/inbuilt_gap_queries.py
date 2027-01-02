import re
import time

from app.language.normalizer import LanguageAnalysis
from app.schemas import (
    AiChatTurnRequest,
    AiChatTurnResponse,
    AiRagCitation,
    AiToolCall,
    AiUsageMetrics,
)

_TRUE_WRITE_WORDS = {
    "add", "create", "insert", "podu", "entry", "save", "new",
    "update", "edit", "change", "maathu", "modify", "set",
    "delete", "remove", "clear",
}

_UNIT_ALIASES = (
    (r"\b(?:hours?|hourly|hrs?|hr)\b", "Hours"),
    (r"\b(?:days?|daily)\b", "Days"),
    (r"\b(?:kilometers?|kilometres?|kms?|km)\b", "Kilometers"),
    (r"\b(?:acres?|acre)\b", "Acre"),
    (r"\b(?:trips?|trip)\b", "Trip"),
    (r"\b(?:loads?|load)\b", "Load"),
    (r"\b(?:tonnes?|tons?|ton)\b", "Ton"),
    (r"\b(?:bags?|bag)\b", "Bag"),
    (r"\b(?:feet|foot|ft)\b", "Feet"),
    (r"\b(?:fixed)\b", "Fixed"),
)

_IMPL_WORDS = {
    "implement", "implements", "implementation", "implemantation",
    "impl", "kalappai", "kalapai", "rotavator", "rotator", "cultivator", "equipment",
}
_VEH_WORDS = {
    "vehicle", "vehicles", "vevical", "vevhicel", "vevicel", "vehical",
    "tractor", "tractors", "lorry", "truck", "tipper", "jcb", "harvester", "trailer",
}
_JOB_WORDS = {"job", "jobs", "order", "orders", "rental"}
_CANCEL_WORDS = {"cancel", "cancle", "canceled", "cancelled", "cancled", "rattu"}
_READ_WORDS = {"list", "show", "get", "give", "all", "find", "check", "display", "report", "view", "filter", "which", "who", "count"}


def _tool_resp(args: dict[str, object], lang: LanguageAnalysis, citations: list[AiRagCitation], started: float) -> AiChatTurnResponse:
    elapsed = max(1, int((time.perf_counter() - started) * 1000))
    return AiChatTurnResponse(
        status="tool_calls",
        reply="",
        detected_language=lang.detected_language,
        tool_calls=[AiToolCall(call_id="local_gap_1", tool_name="query_unified_report", arguments=args)],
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


def _extract_client_name(text: str) -> str | None:
    stop = {
        "client", "customer", "not", "pay", "paid", "payed", "unpaid", "due", "pending",
        "job", "jobs", "list", "show", "give", "get", "all", "for", "of", "the", "bakki",
        "balance", "outstanding", "payment", "payments", "report", "only", "no",
    }
    m1 = re.search(r"\b([A-Za-z][A-Za-z .]{1,28}?)\s+(?:client|customer)\b", text, re.IGNORECASE)
    if m1:
        toks = [w for w in m1.group(1).split() if w.lower() not in stop]
        if toks:
            return " ".join(toks[:3])
    m2 = re.search(r"\b(?:client|customer)\s+([A-Za-z][A-Za-z .]{1,28}?)(?=\s+\b(?:not|unpaid|paid|payed|pay|due|pending|job|jobs|list|balance)\b|$)", text, re.IGNORECASE)
    if m2:
        toks = [w for w in m2.group(1).split() if w.lower() not in stop]
        if toks:
            return " ".join(toks[:3])
    return None


def try_resolve_gap_or_filter_query(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    citations: list[AiRagCitation],
    words: set[str],
    veh_plate: str | None,
    date_args: dict[str, str],
    permitted: set[str],
    started: float,
    corrected_msg: str | None = None,
) -> AiChatTurnResponse | None:
    """Zero-token router for cross-table gap/missing-mapping audits, rate-unit lists, cancelled jobs, and client unpaid jobs."""
    if "query_unified_report" not in permitted:
        return None
    text = corrected_msg or req.message or ""
    low = text.lower()
    if (words & _TRUE_WRITE_WORDS) and not (len(words & {"new"}) == 1 and "new holland" in low):
        return None

    has_impl = bool(words & _IMPL_WORDS)
    has_veh = bool(words & _VEH_WORDS) or bool(veh_plate)
    has_rate = bool(words & {"rate", "rates", "ratecard", "ratecards", "tariff", "charge", "charges", "pricing"})
    has_missing = bool(
        re.search(
            r"\b(?:not\s+map+ed|unmap+ed|no\s+rate|without\s+(?:a\s+)?rate|missing\s+rate|rate\s+(?:card\s+)?illatha|not\s+set|not\s+assigned|no\s+map+ing|rate\s+card\s+not|without\s+rate\s+card)\b",
            low,
        )
    )
    has_without = bool(re.search(r"\b(?:without|no|not\s+having|missing|illatha|unassigned|unused|idle)\b", low))

    base_args: dict[str, object] = dict(date_args)
    if veh_plate:
        base_args["vehicleNumber"] = veh_plate
    raw_low = (req.message or "").lower()
    for id_key, pat in (
        ("customerId", r"\bcustomerid\s+(\d+)\b"),
        ("vehicleId", r"\bvehicleid\s+(\d+)\b"),
        ("implementAssetId", r"\bimplementassetid\s+(\d+)\b"),
        ("userId", r"\buserid\s+(\d+)\b"),
    ):
        im = re.search(pat, raw_low) or re.search(pat, low)
        if im:
            base_args[id_key] = int(im.group(1))

    # 0. Pinned clarification chip re-entry (e.g. "Show unpaid jobs for customerId 12 client Kavin Kumar")
    if "customerId" in base_args and re.search(r"\bunpaid|not\s+pay", low):
        return _tool_resp({**base_args, "reportType": "unpaid", "paymentStatus": "unpaid"}, lang, citations, started)
    if any(k in base_args for k in ("customerId", "vehicleId", "implementAssetId")) and ("report" in words or "show" in words):
        return _tool_resp({**base_args, "reportType": "comprehensive"}, lang, citations, started)

    # 1. Implements or Vehicles NOT mapped to any rate card
    if has_missing and has_impl and not has_veh:
        return _tool_resp({**base_args, "reportType": "gaps", "gapType": "implements_without_rate"}, lang, citations, started)
    if has_missing and has_veh and not has_impl:
        return _tool_resp({**base_args, "reportType": "gaps", "gapType": "vehicles_without_rate"}, lang, citations, started)
    if has_missing and has_rate and not has_veh and not has_impl:
        return _tool_resp({**base_args, "reportType": "gaps", "gapType": "implements_without_rate"}, lang, citations, started)

    # 2. Vehicles / Implements charged by Unit Type (e.g. "hr charge vehicle or implementation list", "acre rate list")
    matched_unit = next((canon for pat, canon in _UNIT_ALIASES if re.search(pat, low)), None)
    if matched_unit and (has_rate or "charge" in words or "per" in words) and (has_veh or has_impl or (words & _READ_WORDS)):
        scope_q = "vehicle_only" if (has_veh and not has_impl) else ("implement_only" if (has_impl and not has_veh) else None)
        args: dict[str, object] = {**base_args, "reportType": "rate_by_unit", "gapType": "assets_by_rate_unit", "unitType": matched_unit}
        if scope_q:
            args["query"] = scope_q
        return _tool_resp(args, lang, citations, started)

    # 3. Cancelled / Scheduled / In-Progress / Completed Job Lists
    if (words & _JOB_WORDS) and (words & _CANCEL_WORDS) and (words & _READ_WORDS or "cancelled" in words or "canceled" in words or "cancled" in words):
        return _tool_resp({**base_args, "reportType": "jobs", "jobStatus": "Cancelled"}, lang, citations, started)
    if (words & _JOB_WORDS) and (words & _READ_WORDS):
        for st_kw, st_val in (
            ("scheduled", "Scheduled"),
            ("completed", "Completed"),
            ("closed", "Closed"),
        ):
            if st_kw in words:
                return _tool_resp({**base_args, "reportType": "jobs", "jobStatus": st_val}, lang, citations, started)
        if "in progress" in low or "ongoing" in low or "running" in words:
            return _tool_resp({**base_args, "reportType": "jobs", "jobStatus": "In_Progress"}, lang, citations, started)

    # 4. Simple client "not pay" / "not payed" / "not paid" / "unpaid" job list
    # Leave rich multi-filter reports (e.g. "report ... driver ... UPI by client") to try_resolve_unified_report_query
    has_rich_report_cue = bool(
        words & {"report", "reports", "wise", "group", "joined", "join", "combined", "driver", "upi", "cash", "bank", "card", "cheque"}
    )
    has_unpaid = bool(
        words & {"unpaid", "bakki", "overdue"}
        or re.search(r"\bnot\s+(?:yet\s+)?pay(?:ed|ing)?\b|\bnot\s+paid\b|\bpending\s+pay", low)
    )
    if not has_rich_report_cue and has_unpaid and (words & (_JOB_WORDS | {"client", "customer"}) or _extract_client_name(text)):
        args = {**base_args, "reportType": "unpaid", "paymentStatus": "unpaid"}
        cust = _extract_client_name(text)
        if cust:
            args["customerName"] = cust
        return _tool_resp(args, lang, citations, started)

    # 5. Idle / unused vehicles or implements (no jobs)
    if has_without and ("idle" in words or "unused" in words or bool(words & _JOB_WORDS)):
        if has_impl and not has_veh:
            return _tool_resp({**base_args, "reportType": "gaps", "gapType": "idle_implements"}, lang, citations, started)
        if has_veh and not has_impl:
            return _tool_resp({**base_args, "reportType": "gaps", "gapType": "idle_vehicles"}, lang, citations, started)
        if words & _JOB_WORDS and not (words & {"driver", "drivers", "crew", "staff", "operator", "loader"}):
            return _tool_resp({**base_args, "reportType": "gaps", "gapType": "idle_vehicles"}, lang, citations, started)

    # 6. Vehicles with no maintenance records logged
    if has_without and has_veh and (words & {"maintenance", "maintance", "service", "services"}):
        return _tool_resp({**base_args, "reportType": "gaps", "gapType": "vehicles_without_maintenance"}, lang, citations, started)

    # 7. Drivers / crew missing salary configs
    if has_without and (words & {"driver", "drivers", "staff", "crew", "loader", "operator"}) and (words & {"salary", "wage", "wages", "config", "configs"}):
        return _tool_resp({**base_args, "reportType": "gaps", "gapType": "drivers_without_salary_config"}, lang, citations, started)

    # 8. Drivers with missing / expired / expiring licenses
    if (words & {"driver", "drivers"}) and (words & {"license", "licence"}) and (has_without or bool(words & {"expired", "expiring", "expiry", "expire"})):
        return _tool_resp({**base_args, "reportType": "gaps", "gapType": "drivers_expiring_license"}, lang, citations, started)

    # 9. Jobs without driver / crew assigned
    if has_without and (words & _JOB_WORDS) and (words & {"driver", "drivers", "crew", "staff", "operator", "loader"}):
        return _tool_resp({**base_args, "reportType": "gaps", "gapType": "jobs_without_crew"}, lang, citations, started)

    # 10. Expenses not linked to any vehicle or implement
    if has_without and (words & {"expense", "expenses"}) and (has_veh or has_impl or "asset" in words or "unassigned" in words):
        return _tool_resp({**base_args, "reportType": "gaps", "gapType": "expenses_without_asset"}, lang, citations, started)

    # 11. Maintenance / Inactive status assets list
    if (has_veh or has_impl or "asset" in words or "assets" in words) and (words & {"inactive", "breakdown", "down"}) and (words & _READ_WORDS or "status" in words):
        return _tool_resp({**base_args, "reportType": "gaps", "gapType": "inactive_assets"}, lang, citations, started)

    return None
