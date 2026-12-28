from datetime import date, timedelta
import re
import time

from app.language.normalizer import LanguageAnalysis
from app.orchestrator.inbuilt_calculator import try_resolve_calculation_query
from app.orchestrator.inbuilt_rate_card_parser import try_resolve_rate_card_entry
from app.orchestrator.inbuilt_reports import try_resolve_unified_report_query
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
    if words & {"quarter", "annual"}:
        return None
    veh_plate = _extract_vehicle_plate(req.message)
    nums = _extract_non_vehicle_numbers(req.message)
    date_args = _resolve_date_range(lang, req.reference_date, words)

    # 0. Rate Card creation (4 scopes, multi-line rates, inline numbered answers, or multi-turn) before _WRITE_EXCLUDES
    rate_card_res = try_resolve_rate_card_entry(req, lang, citations, words, permitted, started)
    if rate_card_res is not None:
        return rate_card_res

    # 1. Explicit OR casual everyday meter update (e.g. "TN56 meter 14850" / "TN56 14850 km")
    has_q_word = "?" in (req.message or "") or bool(words & {"what", "how", "evlo", "check", "show", "list", "status", "report", "calculate"})
    is_meter_cmd = bool(
        (words & {"meter", "odometer", "reading"} and (words & {"update", "set", "entry", "log"} or (not has_q_word and veh_plate and len(nums) == 1)))
        or (not has_q_word and words & {"km", "kms"} and veh_plate and len(nums) == 1)
    )
    if (
        is_meter_cmd
        and not (words & {"maintenance", "oil", "service", "delete", "remove", "job", "expense", "diesel", "rate", "salary"})
        and veh_plate
        and len(nums) == 1
        and float(nums[0]) >= 0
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

    # 2b. Maintenance, Expense, Salary & Profit Calculations (both standalone formulas & live DB tools)
    calc_res = try_resolve_calculation_query(req, lang, citations, words, veh_plate, nums, date_args, permitted, started)
    if calc_res is not None:
        return calc_res

    # All remaining built-in intents are READ-ONLY queries; abort if write/comparison intent present
    if words & _WRITE_EXCLUDES:
        return None

    # 3. Cross-table joined report across all TRAMS tables with arbitrary filters & grouping
    unified_rep = try_resolve_unified_report_query(req, lang, citations, words, veh_plate, date_args, permitted, started)
    if unified_rep is not None:
        return unified_rep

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
        rc_args: dict[str, object] = {}
        if veh_plate:
            rc_args["vehicleNumber"] = veh_plate
            rc_args["query"] = veh_plate
        else:
            cleaned_rc_q = re.sub(
                r"\b(?:rate|cards?|list|show|view|get|search|find|display|check|give|that|this|the|for|of|in|on|with|"
                r"vehicle|vevhicel|vevicel|vehicel|vechicle|vahicle|vandi|matched|match|any|details?|have|has|is|are|"
                r"or|not|available|existing|irukka|iruku|enna|sollu|sollunga|kaattu|kaattunga|kudu|paaru|all|please|pls|"
                r"client|customer)\b",
                " ",
                req.message or "",
                flags=re.IGNORECASE,
            )
            cleaned_rc_q = re.sub(r"[—–\-:,()?]+", " ", cleaned_rc_q)
            cleaned_rc_q = re.sub(r"\s+", " ", cleaned_rc_q).strip()
            if len(cleaned_rc_q) >= 2:
                rc_args["query"] = cleaned_rc_q
        return _ok_tool("search_rate_cards", rc_args, lang, citations, started)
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

    # 3c. Expense search / summary / report
    if words & {"expense", "expenses", "selavu", "kharch", "kharcha"}:
        if "report" in words and "get_reports_summary" in permitted:
            args = {"reportType": "expenses", **date_args}
            if veh_plate:
                args["query"] = veh_plate
            return _ok_tool("get_reports_summary", args, lang, citations, started)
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
    if (
        (words & {"vehicle", "vehicles", "tractor", "lorry", "truck", "jcb", "fleet"})
        and not (words & {"job", "jobs", "maintenance", "service", "skip", "not"})
    ):
        if "search_vehicles" in permitted and (
            veh_plate
            or words & {"list", "show", "search", "find", "status", "km", "hours", "detail", "details", "registered", "all", "current", "check", "available", "what", "my"}
        ):
            return _ok_tool("search_vehicles", {"query": veh_plate or ""}, lang, citations, started)

    if words & {"implement", "implements", "implementation"} and "search_implements" in permitted:
        if words & {"master", "masters"}:
            return _ok_tool("search_implements", {"kind": "masters"}, lang, citations, started)
        return _ok_tool("search_implements", {}, lang, citations, started)

    # 6. Client Details, Client Unpaid / Not-Paid Jobs & Rental Jobs lookup
    has_unpaid_intent = bool(words & {"unpaid", "due", "outstanding", "bakki", "balance"} or ("not" in words and "paid" in words))
    has_client_kw = bool(words & {"client", "clients", "customer", "customers"})
    if (has_client_kw or (has_unpaid_intent and words & {"job", "jobs", "list", "show", "get", "detail", "details", "balance", "bakki", "due", "against", "evlo", "how", "much"})) and not (
        words & {"salary", "wage", "wages", "bata", "driver", "drivers", "crew", "report", "reports", "maintenance", "service", "expense", "expenses", "diesel"}
    ):
        cleaned_cust = re.sub(
            r"\b(?:particular|specific|client|clients|customer|customers|against|for|of|the|job|jobs|detail|details|info|profile|statement|not|paid|payed|unpaid|pending|balance|due|outstanding|list|show|get|all|check|find|what|how|much|evlo|kodukkanum|tharanum|is|are|kaattu|sollu|bakki)\b",
            " ",
            req.message or "",
            flags=re.IGNORECASE,
        )
        cleaned_cust = re.sub(r"[:,\-?]+", " ", cleaned_cust)
        cleaned_cust = re.sub(r"\s+", " ", cleaned_cust).strip()
        cust_q = cleaned_cust if len(cleaned_cust) >= 2 else ""

        if "get_client_details" in permitted and (has_client_kw or cust_q):
            c_args: dict[str, object] = {}
            if cust_q:
                c_args["customerName"] = cust_q
            if has_unpaid_intent:
                c_args["unpaidOnly"] = True
            return _ok_tool("get_client_details", c_args, lang, citations, started)

        if has_unpaid_intent and "search_jobs" in permitted:
            j_args: dict[str, object] = {"unpaidOnly": True}
            if cust_q:
                j_args["customerName"] = cust_q
            return _ok_tool("search_jobs", j_args, lang, citations, started)

    if words & {"job", "jobs"} and not (words & {"payment", "payments"}) and "search_jobs" in permitted:
        args = dict(date_args)
        if veh_plate:
            args["query"] = veh_plate
        return _ok_tool("search_jobs", args, lang, citations, started)

    # 7. Maintenance records
    if words & {"maintenance", "maintance", "service"} and words & {"history", "records", "list", "last", "due", "check"}:
        if "get_maintenance_records" in permitted:
            args = dict(date_args)
            if veh_plate:
                args["query"] = veh_plate
            return _ok_tool("get_maintenance_records", args, lang, citations, started)

    # 8. Dashboard, Financial, Client Receivables, Expenses & AI Training Reports
    if words & {"training", "learned", "feedback", "skill", "skills"} and words & {"report", "reports", "summary", "stats", "status", "list"} and "get_ai_training_report" in permitted:
        return _ok_tool("get_ai_training_report", {"days": 30}, lang, citations, started)
    if "dashboard" in words and words & {"summary", "report", "metrics", "overview", "kpi"} and "get_reports_summary" in permitted:
        return _ok_tool("get_reports_summary", {"reportType": "dashboard"}, lang, citations, started)
    if "financial" in words and words & {"report", "reports", "summary"} and "get_reports_summary" in permitted:
        return _ok_tool("get_reports_summary", {"reportType": "financial", **date_args}, lang, citations, started)
    if words & {"outstanding", "receivable", "receivables", "unpaid"} and words & {"report", "reports", "summary"} and "get_reports_summary" in permitted:
        return _ok_tool("get_reports_summary", {"reportType": "customer_outstanding", **date_args}, lang, citations, started)
    if words & {"expense", "expenses"} and words & {"report", "reports"} and "get_reports_summary" in permitted:
        return _ok_tool("get_reports_summary", {"reportType": "expenses", **date_args}, lang, citations, started)
    if "payroll" in words and "report" in words and "get_reports_summary" in permitted:
        return _ok_tool("get_reports_summary", {"reportType": "driver_payroll", **date_args}, lang, citations, started)
    if "utilization" in words and "report" in words and "get_reports_summary" in permitted:
        return _ok_tool("get_reports_summary", {"reportType": "vehicle_utilization", **date_args}, lang, citations, started)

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
