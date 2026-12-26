from datetime import date, timedelta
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

    # 2. Clear single expense creation (e.g., "TN56 ku diesel 2500 UPI podu")
    if (
        words & {"add", "create", "entry", "log", "save"}
        and not (words & {"update", "edit", "change", "delete", "remove", "job", "maintenance", "service"})
        and words & {"diesel", "petrol", "fuel", "toll", "expense"}
        and len(nums) == 1
        and float(nums[0]) > 0
        and "create_expense" in permitted
    ):
        payment_mode = "UPI" if "upi" in words else ("Card" if "card" in words else ("Bank Transfer" if "bank" in words else "Cash"))
        category = "Fuel" if (words & {"diesel", "petrol", "fuel"}) else ("Toll" if "toll" in words else "General")
        title = "Diesel" if "diesel" in words else ("Fuel" if words & {"petrol", "fuel"} else ("Toll" if "toll" in words else "Expense"))
        args: dict[str, object] = {
            "title": title,
            "amount": nums[0],
            "expenseDate": date_args.get("fromDate", req.reference_date),
            "paymentMode": payment_mode,
            "categoryName": category,
        }
        if veh_plate:
            args["vehicleNumber"] = veh_plate
        return _ok_tool("create_expense", args, lang, citations, started)

    # All remaining built-in intents are READ-ONLY queries; abort if write/comparison intent present
    if words & _WRITE_EXCLUDES:
        return None

    # 3. Expense search / summary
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

    if words & {"implement", "implements"} and "search_implements" in permitted:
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
