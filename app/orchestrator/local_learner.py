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
    r"\b(?!(?:rs|in|to|on|of|at|by|no|pm|am)\b)([A-Z]{2}(?:\s*-?\s*\d{1,2}(?:[A-Z]{1,3}|\s+(?!(?:oil|gas|tea|tax|fee|km|kms|hr|hrs|rs|la|ku|da|aa|pa|for|add|pay|new|old|per|one|two|day|job|tip|ton|bag)\b)[A-Z]{1,2})\s*-?\s*\d{1,4}|\s*-?\s*\d{2}\s+\d{3,4}|-?\d{2,6}))\b",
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
    "salaryAmount",
    "defaultBata",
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
    # Use normalized/typo-corrected hint directly so raw misspellings (e.g. 'sawraj tracter') match clean learned rules
    combined = norm.normalized_english_hint or text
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
    "title", "implementId", "implementName", "implementCategory", "vehicleTypeName",
    "jobKey", "name", "roleName", "phoneNo", "email", "licenseNo", "salaryBasis",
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


_MONEY_KEYS = frozenset({
    "amount", "totalamount", "subtotalamount", "additionalamount",
    "collectedamount", "paidamount", "balanceamount", "pendingamount",
    "earnedamount", "bataallowance", "purchaseprice", "incentive",
    "discount", "totalcollected", "totalpending", "totalrevenue",
    "totalbilled", "totalpaid", "totalpendingbalance", "pendingbalance",
    "totalunpaidbalance", "totalpendingreceivables",
    "totalexpense", "netprofit", "totalpayout", "averageamount",
    "salaryamount", "defaultbata", "waitingchargeperhour", "unitrate",
})

_IGNORE_SCALAR_KEYS = frozenset({
    "pagenumber", "pagesize", "totalpages", "haspreviouspage", "hasnextpage",
    "tenantid", "createdby", "updatedby", "createdat", "updatedat",
    "imageurl", "rcbookurl", "insuranceurl", "fitnesscerturl", "permiturl",
    "billimageurl", "profileimageurl", "logourl", "scope",
    "calctype", "gaptype", "reporttype", "groupby", "totalcount", "appliedfilters",
    "gapsummarynote", "needsclarification", "autocorrectednote",
})

_TOOL_LABELS = {
    "search_organizations": "Organizations",
    "search_users": "Users & Role Members",
    "search_roles": "Access Roles",
    "search_vehicle_masters": "Vehicle Masters",
    "search_rate_cards": "Rate Cards",
    "search_waiting_charges": "Waiting Charges",
    "search_salary_configs": "Salary Configurations",
    "search_payroll_tallies": "Payroll & Wage Tallies",
    "search_bank_accounts": "Bank Accounts",
    "search_system_logs": "System Logs",
    "search_implements": "Implement Assets",
    "search_vehicles": "Fleet Vehicles",
    "search_expenses": "Expenses",
    "get_expense_summary": "Expense Summary",
    "search_expense_categories": "Expense Categories",
    "search_jobs": "Rental Jobs",
    "get_job_details": "Job Details",
    "search_job_payments": "Job Payments",
    "search_drivers": "Drivers",
    "search_customers": "Clients / Customers",
    "search_maintenance_types": "Maintenance Types",
    "get_maintenance_records": "Maintenance Records",
    "get_unsettled_crew": "Unsettled Crew Wages",
    "get_reports_summary": "Report Summary",
    "get_client_details": "Client Details & Statement",
    "get_ai_training_report": "AI Training & Usage Report",
    "get_salary_calculation": "Salary & Payroll Calculation",
    "get_expense_and_profit_calculation": "Expense & Profit Calculation",
    "get_maintenance_due_calculation": "Maintenance Service Calculation",
    "query_unified_report": "Report",
    "search_entities": "Matching Fleet Records",
}


class _CiRow:
    """Case-insensitive dict accessor supporting both PascalCase (.NET) and camelCase JSON."""

    def __init__(self, raw: dict[str, Any]) -> None:
        self._raw = raw
        self._lower = {str(k).lower(): v for k, v in raw.items()}

    def get(self, *names: str) -> Any:
        for name in names:
            key = name.lower()
            if key in self._lower and self._lower[key] is not None and self._lower[key] != "":
                return self._lower[key]
        return None


def _format_item_line(index: int, raw_row: dict[str, Any], tool_name: str) -> str:
    row = _CiRow(raw_row)
    tenant_tag = row.get("TenantName")

    def _with_tenant(details_list: list[str]) -> list[str]:
        if tenant_tag:
            details_list.insert(0, f"Org: {tenant_tag}")
        return details_list

    # 0. Organizations (TenantDto)
    if row.get("BusinessName") is not None and row.get("TenantCode") is not None:
        title = f"{row.get('BusinessName')} ({row.get('TenantCode')})"
        details = []
        if row.get("CompanyEmail"):
            details.append(f"Email: {row.get('CompanyEmail')}")
        if row.get("CompanyPhoneNo"):
            details.append(f"Phone: {row.get('CompanyPhoneNo')}")
        if row.get("IsActive") is not None:
            details.append("Status: Active" if row.get("IsActive") else "Status: Inactive")
        return f"{index}. **{title}**" + (f"\n  - {' | '.join(details)}" if details else "")

    # 0b. Users & Roles (UserDto / CustomerDropdownDto / RoleDto)
    if tool_name == "search_users" or (row.get("PhoneNo") is not None and row.get("Name") is not None and row.get("LicenseNo") is None):
        name = row.get("Name") or "User"
        details = []
        roles_raw = row.get("Roles")
        if isinstance(roles_raw, list) and roles_raw:
            role_names = [str(_CiRow(r).get("RoleName") or "") for r in roles_raw if isinstance(r, dict)]
            role_names = [rn for rn in role_names if rn]
            if role_names:
                details.append(f"Role: {', '.join(role_names)}")
        if row.get("PhoneNo"):
            details.append(f"Phone: {row.get('PhoneNo')}")
        if row.get("Email"):
            details.append(f"Email: {row.get('Email')}")
        if row.get("IsActive") is not None:
            details.append("Active" if row.get("IsActive") else "Inactive")
        _with_tenant(details)
        return f"{index}. **{name}**" + (f"\n  - {' | '.join(details)}" if details else "")

    if row.get("RoleName") is not None and row.get("RoleId") is not None and row.get("SalaryBasisLabel") is None and row.get("UserName") is None:
        details = []
        if row.get("IsGlobal") is not None:
            details.append("Scope: Global" if row.get("IsGlobal") else "Scope: Organization")
        if row.get("Description"):
            details.append(str(row.get("Description")))
        _with_tenant(details)
        return f"{index}. **{row.get('RoleName')}**" + (f"\n  - {' | '.join(details)}" if details else "")

    # 0c. RateCardDto / SalaryConfigDto / AmountTallyDto / AccountNumberDto / AdditionalJobDto / System Logs
    if row.get("RateCardName") is not None:
        details = []
        for k, l in (
            ("VehicleNumber", "Vehicle"),
            ("VehicleTypeName", "Type"),
            ("ImplementationName", "Implement Category"),
            ("ImplementName", "Implement"),
            ("ImplementCode", "Code"),
            ("CustomerName", "Client"),
        ):
            if row.get(k):
                details.append(f"{l}: {row.get(k)}")
        rc_items = row.get("Items")
        if isinstance(rc_items, list) and rc_items:
            rate_parts = []
            for it in rc_items[:3]:
                if isinstance(it, dict):
                    ci_it = _CiRow(it)
                    ut = ci_it.get("UnitTypeLabel", "UnitType") or "Unit"
                    ur = ci_it.get("UnitRate")
                    if ur is not None:
                        rate_parts.append(f"{ut}: {_fmt_inr(ur)}")
            if rate_parts:
                details.append(", ".join(rate_parts))
        if row.get("WaitingChargePerHour") is not None:
            details.append(f"Waiting/hr: {_fmt_inr(row.get('WaitingChargePerHour'))}")
        if row.get("MatchScope"):
            details.append(f"Matched: {row.get('MatchScope')}")
        _with_tenant(details)
        return f"{index}. **{row.get('RateCardName')}**" + (f"\n  - {' | '.join(details)}" if details else "")

    if row.get("SalaryConfigId") is not None:
        title = row.get("UserName") or row.get("RoleName") or "Salary Rule"
        details = []
        if row.get("RoleName"):
            details.append(f"Role: {row.get('RoleName')}")
        if row.get("SalaryBasisLabel"):
            details.append(f"Basis: {row.get('SalaryBasisLabel')}")
        if row.get("SalaryAmount") is not None:
            details.append(_fmt_inr(row.get("SalaryAmount")))
        if row.get("DefaultBata") is not None:
            details.append(f"Bata: {_fmt_inr(row.get('DefaultBata'))}")
        _with_tenant(details)
        return f"{index}. **{title}**" + (f"\n  - {' | '.join(details)}" if details else "")

    if row.get("BankName") is not None and row.get("IFSC") is not None:
        title = f"{row.get('UserName') or 'Account'} — {row.get('BankName')}"
        details = [f"Acc: {row.get('AccountNo')}", f"IFSC: {row.get('IFSC')}"]
        if row.get("BranchName"):
            details.append(str(row.get("BranchName")))
        _with_tenant(details)
        return f"{index}. **{title}**\n  - {' | '.join(details)}"

    # 1. ImplementationMasterDto
    if row.get("ImplementationMasterId") is not None and row.get("ImplementCode") is None:
        title = row.get("ImplementationName", "Name")
        details = []
        vtype = row.get("TypeName")
        if vtype:
            details.append(f"Vehicle Type: {vtype}")
        is_global = row.get("IsGlobal")
        if is_global is not None:
            details.append("Scope: Global" if is_global else "Scope: Organization")
        is_active = row.get("IsActive")
        if is_active is not None:
            details.append("Status: Active" if is_active else "Status: Inactive")
        desc = row.get("Description")
        if desc:
            details.append(str(desc))
        _with_tenant(details)
        return f"{index}. **{title}**" + (f"\n  - {' | '.join(details)}" if details else "")

    # 2. ImplementAssetDto
    if row.get("ImplementCode") is not None:
        code = row.get("ImplementCode")
        name = row.get("Name") or row.get("ImplementationName") or "Implement"
        title = f"{code} — {name}" if str(name) != str(code) else str(code)
        details = []
        mtype = row.get("ImplementationName")
        if mtype:
            details.append(f"Master Type: {mtype}")
        own = row.get("OwnershipTypeLabel") or row.get("OwnershipType")
        if own is not None:
            details.append(f"Ownership: {own}")
        st = row.get("StatusLabel") or row.get("Status")
        if st is not None:
            details.append(f"Status: {st}")
        _with_tenant(details)
        return f"{index}. **{title}**" + (f"\n  - {' | '.join(details)}" if details else "")

    if row.get("PendingBalance") is not None and row.get("CustomerName") is None and row.get("Name") is not None:
        details = [f"Phone: {row.get('PhoneNo') or '-'}", f"Unpaid Jobs: {row.get('UnpaidJobsCount') or 0}/{row.get('TotalJobs') or 0}", f"Pending: {_fmt_inr(row.get('PendingBalance'))}"]
        keys = row.get("UnpaidJobKeys")
        if isinstance(keys, list) and keys:
            details.append(f"Jobs: {', '.join(str(k) for k in keys)}")
        _with_tenant(details)
        return f"{index}. **{row.get('Name')}**\n  - {' | '.join(details)}"

    if row.get("CustomerName") is not None and row.get("PendingBalance") is not None and row.get("JobKey") is None:
        details = [f"Unpaid Jobs: {row.get('UnpaidJobsCount') or 0}", f"Pending: {_fmt_inr(row.get('PendingBalance'))}"]
        keys = row.get("UnpaidJobKeys")
        if isinstance(keys, list) and keys:
            details.append(", ".join(str(k) for k in keys[:4]))
        return f"{index}. **{row.get('CustomerName')}**\n  - {' | '.join(details)}"

    # 3. VehicleResponseDto
    if row.get("VehicleNumber") is not None and tool_name == "search_vehicles":
        vnum = row.get("VehicleNumber")
        model = row.get("ModelName")
        vtype = row.get("TypeName")
        title = f"{vnum}" + (f" — {model}" if model else "") + (f" ({vtype})" if vtype else "")
        details = []
        if row.get("BrandName"):
            details.append(f"Brand: {row.get('BrandName')}")
        if row.get("FuelName"):
            details.append(f"Fuel: {row.get('FuelName')}")
        if row.get("CurrentKilometers") is not None:
            details.append(f"Meter: {row.get('CurrentKilometers')}")
        st = row.get("VehicleStatusLabel") or row.get("StatusLabel")
        if st:
            details.append(f"Status: {st}")
        _with_tenant(details)
        return f"{index}. **{title}**" + (f"\n  - {' | '.join(details)}" if details else "")

    # 4. Generic entities (Expense, Job, Driver, Maintenance, Crew, Vehicle Masters, System Logs)
    code_prefix = row.get("JobKey") or row.get("ImplementCode")
    main_label = (
        row.get("Title")
        or row.get("CustomerName")
        or row.get("CategoryName")
        or row.get("TypeName")
        or row.get("BrandName")
        or row.get("FuelName")
        or row.get("Name")
        or row.get("UserName")
        or row.get("DriverName")
        or row.get("MaintenanceTypeName")
        or row.get("TableName")
        or row.get("RequestPath")
        or row.get("EventTypeLabel")
        or row.get("VehicleNumber")
        or f"#{row.get('Id', index)}"
    )
    if tool_name == "search_entities":
        ent_type = row.get("Type") or "Record"
        ent_title = row.get("Title") or row.get("Name") or f"#{row.get('Id', index)}"
        ent_sub = row.get("Subtitle")
        parts = [str(ent_sub)] if ent_sub else []
        _with_tenant(parts)
        return f"{index}. **{ent_type}: {ent_title}**" + (f"\n  - {' | '.join(parts)}" if parts else "")

    if code_prefix and str(code_prefix) not in str(main_label):
        label = f"{code_prefix} — {main_label}"
    else:
        label = str(main_label)

    details = []
    for lbl, keys in (
        ("Vehicle", ("VehicleNumber",)),
        ("Category", ("CategoryName", "Category")),
        ("Date", ("ExpenseDate", "JobStartDate", "ServiceDate", "WorkDate")),
        ("Mode", ("PaymentMode", "PaymentType")),
        ("Type", ("TransactionTypeLabel", "ActionLabel", "EventTypeLabel")),
        ("Role", ("RoleName",)),
        ("License", ("LicenseNo",)),
        ("Expiry", ("LicenseExpiryDate",)),
        ("Status", ("JobStatusLabel", "SettlementStatusLabel", "SettlementStatus", "StatusLabel", "Status")),
        ("Vendor", ("VendorName",)),
        ("Reason", ("Reason",)),
        ("Message", ("ErrorMessage",)),
    ):
        val = row.get(*keys)
        if val is not None and str(val) != str(main_label):
            details.append(f"{lbl}: {val}")

    for money_key in ("Amount", "TotalAmount", "CollectedAmount", "BalanceAmount", "EarnedAmount", "PendingAmount"):
        val = row.get(money_key)
        if val is not None:
            details.append(_fmt_inr(val))
            break
    if row.get("Incentive") is not None:
        details.append(f"Bata: {_fmt_inr(row.get('Incentive'))}")
    if row.get("ServiceReading") is not None:
        details.append(f"Reading: {row.get('ServiceReading')}")
    elif row.get("CurrentKilometers") is not None:
        details.append(f"Meter: {row.get('CurrentKilometers')}")

    _with_tenant(details)
    return f"{index}. **{label}**" + (f"\n  - {' | '.join(details)}" if details else "")


def _format_single_tool_output(out: AiToolExecutionOutput) -> str:
    try:
        data = json.loads(out.output_json) if out.output_json else {}
    except json.JSONDecodeError:
        return out.output_json or "Done."

    if not out.succeeded:
        if isinstance(data, dict):
            err = _CiRow(data).get("error")
            if err:
                return str(err)
        return "Unable to fetch those records right now."

    # Handle top-level array results (e.g. get_unsettled_crew)
    if isinstance(data, list):
        label = _TOOL_LABELS.get(out.tool_name, "Results")
        if len(data) == 0:
            return f"No {label.lower()} found."
        lines = [f"**{label} ({len(data)}):**"]
        for idx, row in enumerate(data[:15], start=1):
            if isinstance(row, dict):
                lines.append(_format_item_line(idx, row, out.tool_name))
        if len(data) > 15:
            lines.append(f"_...and {len(data) - 15} more record(s)._")
        return "\n".join(lines)

    if not isinstance(data, dict):
        return json.dumps(data, ensure_ascii=False)

    ci = _CiRow(data)
    # Handle Single Client Statement (get_client_details)
    profile_raw = ci.get("ClientProfile")
    if isinstance(profile_raw, dict):
        pr = _CiRow(profile_raw)
        lines = [f"**Client Details — {pr.get('Name') or 'Client'}**"]
        contact = []
        if pr.get("PhoneNo"):
            contact.append(f"Phone: {pr.get('PhoneNo')}")
        if pr.get("Email"):
            contact.append(f"Email: {pr.get('Email')}")
        if pr.get("Address"):
            contact.append(f"Address: {pr.get('Address')}")
        if pr.get("TenantName"):
            contact.append(f"Org: {pr.get('TenantName')}")
        if contact:
            lines.append("- " + " | ".join(contact))
        lines.append(
            f"- **Jobs:** {ci.get('TotalJobs') or 0} total | **Unpaid Jobs:** {ci.get('UnpaidJobsCount') or 0}"
        )
        lines.append(
            f"- **Billed:** {_fmt_inr(ci.get('TotalBilled') or 0)} | **Paid:** {_fmt_inr(ci.get('TotalPaid') or 0)} | **Pending Balance:** {_fmt_inr(ci.get('TotalPendingBalance') or 0)}"
        )
        unpaid_jobs = ci.get("UnpaidJobs")
        if isinstance(unpaid_jobs, list) and unpaid_jobs:
            lines.append("\n**Not-Paid / Unpaid Jobs:**")
            for idx, j in enumerate(unpaid_jobs[:12], start=1):
                if isinstance(j, dict):
                    jr = _CiRow(j)
                    lines.append(
                        f"{idx}. **{jr.get('JobKey')}** ({jr.get('JobStartDate')}) — {jr.get('JobStatusLabel') or ''} | Balance: {_fmt_inr(jr.get('BalanceAmount') or 0)} (of {_fmt_inr(jr.get('TotalAmount') or 0)})"
                    )
        else:
            lines.append("\n_No pending unpaid jobs for this client._")
        return "\n".join(lines)

    # Handle AI Training & Usage Report (get_ai_training_report)
    if ci.get("ReportType") == "ai_training_report":
        lines = [
            f"**AI Training & Usage Report (Last {ci.get('WindowDays') or 30} Days)**",
            f"- **Total AI Requests:** {ci.get('TotalAiRequests') or 0} (**Zero-Token Local Calls:** {ci.get('ZeroTokenLocalCalls') or 0})",
            f"- **Approved Training Rules:** {ci.get('ApprovedTrainingRules') or 0} (`[LOCAL_SKILL]`: {ci.get('LocalSkillRecipes') or 0}, `[LOCAL_QA]`: {ci.get('LocalStaticQaRules') or 0}) | **Pending Review:** {ci.get('PendingReviewCount') or 0}",
            f"- **Cloud Tokens:** {ci.get('TotalTokens') or 0} | **Estimated Cost:** ${float(ci.get('TotalEstimatedCostUsd') or 0):.4f}",
        ]
        recent_rules = ci.get("RecentApprovedRules")
        if isinstance(recent_rules, list) and recent_rules:
            lines.append("\n**Recent Active Rules:**")
            for idx, rr in enumerate(recent_rules[:6], start=1):
                if isinstance(rr, dict):
                    lines.append(f"{idx}. \"{_CiRow(rr).get('UserPrompt')}\"")
        return "\n".join(lines)

    # Handle Calculation Tool Outputs (Salary, Expense & Profit, Maintenance Due)
    calc_type = ci.get("CalcType")
    if calc_type == "salary_calculation":
        lines = [
            f"**Salary Calculation — {ci.get('UserName') or 'Staff'} ({ci.get('Year')}-{int(ci.get('Month') or 1):02d})**",
            f"- **Monthly Base Pro-ration:** `{_fmt_inr(ci.get('MonthlyFixedBase') or 0)} × ({ci.get('EffectiveMonthlyDays') or 0}/{ci.get('DaysInMonth') or 30} days)` = **{_fmt_inr(ci.get('ProratedMonthlyPay') or 0)}** *(Daily Override Days: {ci.get('DailyWageOverrideDays') or 0})*",
            f"- **Daily & Job Wages:** Daily {_fmt_inr(ci.get('DailyWageEarned') or 0)} + Other Jobs {_fmt_inr(ci.get('OtherJobWagesEarned') or 0)} + Bata {_fmt_inr(ci.get('BataTotal') or 0)}",
            f"- **Gross Calculated Pay:** **{_fmt_inr(ci.get('GrossCalculatedPay') or 0)}**",
            f"- **Payouts & Deductions:** Salary {_fmt_inr(ci.get('SalaryPaid') or 0)} | Bonus {_fmt_inr(ci.get('BonusPaid') or 0)} | Incentives {_fmt_inr(ci.get('IncentivesPaid') or 0)} | Withdrawals/Fines -{_fmt_inr(ci.get('NetDeductions') or 0)}",
            f"- **Net Balance Due:** **{_fmt_inr(ci.get('NetBalanceDue') or 0)}** *(Unsettled Jobs: {ci.get('UnsettledJobsCount') or 0}, {_fmt_inr(ci.get('UnsettledPendingAmount') or 0)})*",
        ]
        return "\n".join(lines)

    if calc_type == "fleet_salary_calculation":
        lines = [
            f"**Fleet Payroll Calculation ({ci.get('Year')}-{int(ci.get('Month') or 1):02d}, {ci.get('StaffCount') or 0} staff)**",
            f"- **Total Earned Wages:** {_fmt_inr(ci.get('TotalEarnedWages') or 0)} | **Paid Salary & Bonus:** {_fmt_inr(ci.get('TotalPaidSalaryAndBonuses') or 0)}",
            f"- **Total Incentives:** {_fmt_inr(ci.get('TotalIncentives') or 0)} | **Total Deductions:** -{_fmt_inr(ci.get('TotalDeductions') or 0)} | **Unsettled Pending:** **{_fmt_inr(ci.get('TotalUnsettledJobWages') or 0)}**",
        ]
        for idx, row in enumerate((ci.get("Items") or [])[:12], start=1):
            if isinstance(row, dict):
                r = _CiRow(row)
                lines.append(f"{idx}. **{r.get('DriverName') or 'Staff'}** — Earned: {_fmt_inr(r.get('TotalEarnedWages') or 0)} | Paid: {_fmt_inr(r.get('TotalPaidSalaryAndBonuses') or 0)} | Deducted: {_fmt_inr(r.get('TotalDeductions') or 0)}")
        return "\n".join(lines)

    if calc_type == "expense_and_profit_calculation":
        scope = ci.get("VehicleNumber") or "All Fleet & General"
        lines = [
            f"**Expense & Profit Calculation ({scope})** — {ci.get('ExpenseCount') or 0} expense(s)",
            f"- **Total Expenses:** **{_fmt_inr(ci.get('TotalExpenseAmount') or 0)}** (Fuel: {_fmt_inr(ci.get('FuelExpenseTotal') or 0)} | Maintenance/Repair: {_fmt_inr(ci.get('MaintenanceExpenseTotal') or 0)} | Other: {_fmt_inr(ci.get('OtherExpenseTotal') or 0)})",
        ]
        if ci.get("TotalJobRevenue") is not None:
            lines.append(f"- **Job Revenue:** {_fmt_inr(ci.get('TotalJobRevenue') or 0)} | **Collected:** {_fmt_inr(ci.get('TotalCollectedPayments') or 0)} | **Receivable:** {_fmt_inr(ci.get('PendingReceivables') or 0)}")
        if ci.get("CrewPayrollNetPaid") is not None:
            lines.append(f"- **Crew Payroll Net Paid:** {_fmt_inr(ci.get('CrewPayrollNetPaid') or 0)}")
        if ci.get("NetOperatingProfit") is not None:
            lines.append(f"- **Net Operating Profit:** **{_fmt_inr(ci.get('NetOperatingProfit') or 0)}**")
        cats = ci.get("ByCategory")
        if isinstance(cats, list) and cats:
            cat_parts = [f"{_CiRow(c).get('Category')}: {_fmt_inr(_CiRow(c).get('Total') or 0)}" for c in cats[:6] if isinstance(c, dict)]
            if cat_parts:
                lines.append("- **By Category:** " + " | ".join(cat_parts))
        return "\n".join(lines)

    if calc_type == "maintenance_due_calculation":
        lines = [
            f"**Maintenance & Service Interval Calculation ({ci.get('TotalMaintenanceRecords') or 0} records)**",
            f"- **Overdue:** {ci.get('OverdueCount') or 0} | **Due Soon (<=250):** {ci.get('DueSoonCount') or 0}" + (f" | **Maintenance Spend:** {_fmt_inr(ci.get('TotalMaintenanceExpenseCost') or 0)}" if ci.get("TotalMaintenanceExpenseCost") is not None else ""),
        ]
        for idx, row in enumerate((ci.get("Items") or [])[:12], start=1):
            if isinstance(row, dict):
                r = _CiRow(row)
                rem = r.get("RemainingUnits")
                rem_txt = f"{rem} left" if rem is not None else "Meter n/a"
                lines.append(f"{idx}. **{r.get('AssetLabel')}** ({r.get('MaintenanceName')}) — {r.get('AlertStatus')} | Current: {r.get('CurrentMeter') or '-'} → Next: {r.get('NextServiceReading')} ({rem_txt})")
        return "\n".join(lines)

    if calc_type == "unified_cross_table_report":
        tot_raw = ci.get("Totals") or {}
        tot = _CiRow(tot_raw) if isinstance(tot_raw, dict) else _CiRow({})
        raw_rep = str(ci.get("ReportType") or "comprehensive").strip().lower()
        friendly_titles = {
            "implements_without_rate": "Implements Without Rate Card",
            "vehicles_without_rate": "Vehicles Without Rate Card",
            "assets_by_rate_unit": "Rate Cards by Unit",
            "idle_vehicles": "Vehicles Without Jobs",
            "idle_implements": "Unused Implements",
            "vehicles_without_maintenance": "Vehicles Without Service Records",
            "drivers_without_salary_config": "Staff Without Salary Rules",
            "drivers_expiring_license": "Drivers With Missing or Expiring License",
            "jobs_without_crew": "Jobs Without Driver / Crew",
            "expenses_without_asset": "General Expenses",
            "inactive_assets": "Inactive or Maintenance Assets",
            "comprehensive": "Summary Report",
            "unpaid": "Unpaid Jobs",
            "jobs": "Jobs",
            "payments": "Payments",
            "profit": "Profit Report",
            "expenses": "Expenses",
            "maintenance": "Maintenance",
            "vehicle": "Vehicle Summary",
            "client": "Client Summary",
            "crew": "Crew Summary",
            "implement": "Implement Summary",
        }
        rep_title = friendly_titles.get(raw_rep, raw_rep.replace("_", " ").title())
        grp_lbl = str(ci.get("GroupBy") or "none").strip().lower()
        raw_scope = str(ci.get("Scope") or "").strip()
        # Only show organization scope when Developer views multiple orgs ("AllOrganizations")
        scope_suffix = " (All Organizations)" if raw_scope.lower() == "allorganizations" else ""

        if ci.get("NeedsClarification"):
            prompt_txt = ci.get("ClarificationPrompt") or "Multiple records matched. Please confirm which one you mean:"
            opts = ci.get("ClarificationOptions") or []
            cl_lines = [prompt_txt]
            for idx, opt_raw in enumerate(opts[:10], start=1):
                if isinstance(opt_raw, dict):
                    lbl = opt_raw.get("Label") or opt_raw.get("label") or ""
                    if lbl:
                        cl_lines.append(f"{idx}. **{lbl}**")
            return "\n".join(cl_lines)

        af = ci.get("AppliedFilters")
        friendly_filter_labels = {
            "fromdate": "From",
            "todate": "To",
            "customer": "Client",
            "vehicle": "Vehicle",
            "vehicletype": "Vehicle Type",
            "brand": "Brand",
            "fueltype": "Fuel",
            "implement": "Implement",
            "implementcategory": "Category",
            "crew": "Staff",
            "role": "Role",
            "jobkey": "Job",
            "jobstatus": "Status",
            "paymentstatus": "Payment",
            "paymentmode": "Mode",
            "expensecategory": "Category",
            "maintenancetype": "Service",
            "worklocation": "Location",
            "unittype": "Unit",
        }
        # Never show internal developer filter keys like GapType / ReportType / GroupBy / Query
        filter_parts: list[str] = []
        unit_title_prefix = ""
        if isinstance(af, dict):
            for fk, fv in af.items():
                if not fv:
                    continue
                fk_low = str(fk).strip().lower()
                if fk_low in {"gaptype", "reporttype", "groupby", "query"}:
                    continue
                if fk_low == "unittype" and raw_rep == "assets_by_rate_unit":
                    unit_title_prefix = f"{fv} "
                    continue
                label = friendly_filter_labels.get(fk_low)
                if label:
                    filter_parts.append(f"{label}: {str(fv).replace('_', ' ')}")

        grp_suffix = f" by {grp_lbl.title()}" if grp_lbl != "none" else ""
        gap_rows = ci.get("GapRows")
        gap_note = ci.get("GapSummaryNote")
        if isinstance(gap_rows, list) and (gap_rows or gap_note):
            title = f"{unit_title_prefix}{rep_title}" if unit_title_prefix else rep_title
            count_suffix = f" ({len(gap_rows)})" if gap_rows else ""
            lines = [f"**{title}{count_suffix}{scope_suffix}**"]
            if filter_parts:
                lines.append("*" + " · ".join(filter_parts) + "*")
            if ci.get("AutoCorrectedNote"):
                lines.append(f"*Auto-matched: {ci.get('AutoCorrectedNote')}*")
            if not gap_rows:
                lines.append(str(gap_note or "No matching records found."))
                return "\n".join(lines)

            redundant_statuses = {
                "no rate card mapped", "no jobs assigned", "no service record",
                "no salary config", "no driver / crew", "unassigned / general",
            }
            for idx, gr_raw in enumerate(gap_rows[:25], start=1):
                if not isinstance(gr_raw, dict):
                    continue
                gr = _CiRow(gr_raw)
                raw_cat = str(gr.get("Category") or "").strip()
                # Flatten nested "Implement (Rotavator)" -> "Rotavator"
                m_nested = re.match(r"^Implement\s*\((.+)\)$", raw_cat, flags=re.IGNORECASE)
                clean_cat = m_nested.group(1).strip() if m_nested else raw_cat
                raw_status = str(gr.get("StatusLabel") or "").strip()
                tenant_tag = f" ({gr.get('TenantName')})" if gr.get("TenantName") else ""
                bits = []
                if clean_cat and clean_cat.lower() != "uncategorized":
                    bits.append(clean_cat)
                if raw_status and raw_status.lower() not in redundant_statuses:
                    bits.append(f"**{raw_status}**")
                if gr.get("Detail"):
                    bits.append(str(gr.get("Detail")))
                meta = (" | " + " | ".join(bits)) if bits else ""
                lines.append(
                    f"{idx}. **{gr.get('CodeOrPlate') or '-'}** — {gr.get('NameOrLabel') or '-'}{tenant_tag}{meta}"
                )
            return "\n".join(lines)

        lines = [f"**{rep_title}{grp_suffix}{scope_suffix}**"]
        if filter_parts:
            lines.append("*" + " · ".join(filter_parts) + "*")
        if ci.get("AutoCorrectedNote"):
            lines.append(f"*Auto-matched: {ci.get('AutoCorrectedNote')}*")

        kpi_parts = [
            f"Jobs: **{tot.get('TotalJobsCount') or 0}**" + (f" (Unpaid: {tot.get('UnpaidJobsCount') or 0})" if tot.get("UnpaidJobsCount") else ""),
            f"Expenses: **{tot.get('TotalExpensesCount') or 0}**",
            f"Maintenance: **{tot.get('TotalMaintenanceCount') or 0}**" + (f" (Overdue: {tot.get('OverdueMaintenanceCount') or 0})" if tot.get("OverdueMaintenanceCount") else ""),
        ]
        if tot.get("TotalPayrollTalliesCount"):
            kpi_parts.append(f"Payroll: **{tot.get('TotalPayrollTalliesCount')}**")
        lines.append("- **Records:** " + " | ".join(kpi_parts))

        fin_parts = []
        if tot.get("TotalBilled") is not None:
            fin_parts.append(f"Billed: **{_fmt_inr(tot.get('TotalBilled') or 0)}**")
        if tot.get("TotalCollected") is not None:
            fin_parts.append(f"Collected: **{_fmt_inr(tot.get('TotalCollected') or 0)}**")
        if tot.get("TotalPendingBalance") is not None:
            fin_parts.append(f"Pending: **{_fmt_inr(tot.get('TotalPendingBalance') or 0)}**")
        if tot.get("TotalExpenses") is not None:
            fin_parts.append(f"Expenses: **{_fmt_inr(tot.get('TotalExpenses') or 0)}**")
        if tot.get("TotalPayrollPaid") is not None:
            fin_parts.append(f"Payroll Paid: **{_fmt_inr(tot.get('TotalPayrollPaid') or 0)}**")
        if tot.get("NetOperatingProfit") is not None:
            fin_parts.append(f"Net Profit: **{_fmt_inr(tot.get('NetOperatingProfit') or 0)}**")
        if fin_parts:
            lines.append("- **Totals:** " + " | ".join(fin_parts))

        groups = ci.get("GroupedSummaries")
        if isinstance(groups, list) and groups:
            grp_heading = f"Summary by {grp_lbl.title()}" if grp_lbl != "none" else "Summary"
            lines.append(f"\n**{grp_heading}:**")
            for idx, g_raw in enumerate(groups[:10], start=1):
                if not isinstance(g_raw, dict):
                    continue
                g = _CiRow(g_raw)
                g_bits = []
                if g.get("JobsCount"):
                    g_bits.append(f"Jobs: {g.get('JobsCount')}")
                if g.get("TotalBilled") is not None:
                    g_bits.append(f"Billed {_fmt_inr(g.get('TotalBilled') or 0)}")
                if g.get("PendingBalance"):
                    g_bits.append(f"Balance {_fmt_inr(g.get('PendingBalance') or 0)}")
                if g.get("TotalExpenses") is not None:
                    g_bits.append(f"Exp {_fmt_inr(g.get('TotalExpenses') or 0)}")
                if g.get("MaintenanceCount"):
                    g_bits.append(f"Maint: {g.get('MaintenanceCount')}")
                if g.get("TotalPayrollPaid") is not None:
                    g_bits.append(f"Payroll {_fmt_inr(g.get('TotalPayrollPaid') or 0)}")
                if g.get("NetAmount") is not None:
                    g_bits.append(f"Net {_fmt_inr(g.get('NetAmount') or 0)}")
                lines.append(f"{idx}. **{g.get('GroupKey')}** — " + " | ".join(g_bits))

        job_rows = ci.get("JobRows")
        if isinstance(job_rows, list) and job_rows:
            lines.append("\n**Jobs:**")
            for idx, j_raw in enumerate(job_rows[:8], start=1):
                if not isinstance(j_raw, dict):
                    continue
                j = _CiRow(j_raw)
                vehs = ", ".join(j.get("Vehicles") or []) or "-"
                imps = ", ".join(j.get("Implements") or [])
                crew = ", ".join(j.get("CrewMembers") or [])
                asset_txt = vehs + (f" + {imps}" if imps else "")
                bal_txt = f" | Bal: {_fmt_inr(j.get('BalanceAmount') or 0)}" if j.get("BalanceAmount") is not None else ""
                lines.append(
                    f"{idx}. **{j.get('JobKey')}** [{j.get('JobStatus') or '-'}] ({j.get('JobStartDate')}) — {j.get('CustomerName')} | {asset_txt}"
                    + (f" | Crew: {crew}" if crew else "")
                    + f" | Amt: {_fmt_inr(j.get('TotalAmount') or 0)}{bal_txt}"
                )

        exp_rows = ci.get("ExpenseRows")
        if isinstance(exp_rows, list) and exp_rows:
            lines.append("\n**Expenses:**")
            for idx, e_raw in enumerate(exp_rows[:8], start=1):
                if not isinstance(e_raw, dict):
                    continue
                e = _CiRow(e_raw)
                asset = e.get("VehicleNumber") or e.get("ImplementName") or "General"
                lines.append(
                    f"{idx}. **{e.get('Title')}** ({e.get('ExpenseDate')}) — {e.get('CategoryName')} | {asset} | {e.get('PaymentMode')} | {_fmt_inr(e.get('Amount') or 0)}"
                )

        maint_rows = ci.get("MaintenanceRows")
        if isinstance(maint_rows, list) and maint_rows:
            lines.append("\n**Maintenance:**")
            for idx, m_raw in enumerate(maint_rows[:6], start=1):
                if not isinstance(m_raw, dict):
                    continue
                m = _CiRow(m_raw)
                lines.append(
                    f"{idx}. **{m.get('AssetLabel')}** — {m.get('MaintenanceTypeName')} ({m.get('ServiceDate')}) | {m.get('AlertStatus')}"
                    + (f" | Spend: {_fmt_inr(m.get('LinkedExpenseCost') or 0)}" if m.get("LinkedExpenseCost") else "")
                )

        pay_rows = ci.get("PayrollRows")
        if isinstance(pay_rows, list) and pay_rows:
            lines.append("\n**Payroll:**")
            for idx, p_raw in enumerate(pay_rows[:6], start=1):
                if not isinstance(p_raw, dict):
                    continue
                p = _CiRow(p_raw)
                lines.append(
                    f"{idx}. **{p.get('StaffName')}** ({p.get('RoleName')}) — {p.get('TransactionType')} {_fmt_inr(p.get('Amount') or 0)}"
                    + (f" | {p.get('JobKey')}" if p.get("JobKey") else "")
                )

        if not any([job_rows, exp_rows, maint_rows, pay_rows, groups]):
            lines.append("\n_No matching records found._")
        return "\n".join(lines)

    items = ci.get("Items")
    total_count = ci.get("TotalCount", "Count")
    if isinstance(items, list):
        is_master_rows = bool(items and isinstance(items[0], dict) and _CiRow(items[0]).get("ImplementationMasterId") is not None and _CiRow(items[0]).get("ImplementCode") is None)
        base_title = "Implementation Masters" if (out.tool_name == "search_implements" and is_master_rows) else _TOOL_LABELS.get(out.tool_name, "Records")
        shown_count = total_count if total_count is not None else len(items)
        if len(items) == 0:
            msg = ci.get("Message")
            return str(msg) if msg else f"No matching {base_title.lower()} found."
        total_money = ci.get("TotalUnpaidBalance", "TotalPendingReceivables", "TotalAmount", "TotalCollected", "TotalPending")
        header = f"**{base_title} ({shown_count})**" + (f" · Total: {_fmt_inr(total_money)}" if total_money is not None else "") + ":"
        filter_note = ci.get("FilterNote")
        lines = [f"{header}\n*{filter_note}*" if filter_note else header]
        for idx, row in enumerate(items[:15], start=1):
            if isinstance(row, dict):
                lines.append(_format_item_line(idx, row, out.tool_name))
        if len(items) > 15:
            lines.append(f"_...and {len(items) - 15} more record(s)._")
        return "\n".join(lines)

    # Handle ExpenseSummaryDto (TotalAmount, TotalCount, ByCategory)
    by_cat = ci.get("ByCategory")
    if isinstance(by_cat, list):
        amt = ci.get("TotalAmount") or 0
        cnt = ci.get("TotalCount") or 0
        lines = [f"**Expense Summary:** {cnt} expense(s) totaling **{_fmt_inr(amt)}**"]
        for idx, c in enumerate(by_cat[:12], start=1):
            if isinstance(c, dict):
                crow = _CiRow(c)
                lines.append(f"{idx}. **{crow.get('CategoryName') or 'Category'}** — {_fmt_inr(crow.get('TotalAmount') or 0)} ({crow.get('Count') or 0} item(s))")
        return "\n".join(lines)

    parts: list[str] = []
    title = _TOOL_LABELS.get(out.tool_name, "Details")
    scalar_pairs: list[str] = []
    for k, v in data.items():
        low = str(k).lower()
        if low in _IGNORE_SCALAR_KEYS or not isinstance(v, (str, int, float, bool)):
            continue
        formatted = _fmt_inr(v) if low in _MONEY_KEYS else v
        scalar_pairs.append(f"- **{k}:** {formatted}")

    if not scalar_pairs and not parts:
        return f"**{title}:** No records available."
    return f"**{title}:**\n" + "\n".join(scalar_pairs[:12])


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
