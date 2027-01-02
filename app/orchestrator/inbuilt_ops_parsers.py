import re

from app.language.normalizer import LanguageAnalysis
from app.orchestrator.local_learner import (
    _extract_non_vehicle_numbers,
    _extract_vehicle_plate,
)
from app.schemas import AiChatTurnRequest, AiChatTurnResponse

_UNIT_MAP = (
    ("hours", "Hours"), ("hour", "Hours"), ("hrs", "Hours"), ("hr", "Hours"),
    ("days", "Days"), ("day", "Days"),
    ("kilometers", "Kilometers"), ("kilometer", "Kilometers"), ("kms", "Kilometers"), ("km", "Kilometers"),
    ("acres", "Acre"), ("acre", "Acre"),
    ("trips", "Trip"), ("trip", "Trip"),
    ("loads", "Load"), ("load", "Load"),
    ("tons", "Ton"), ("ton", "Ton"),
    ("bags", "Bag"), ("bag", "Bag"),
    ("feet", "Feet"), ("foot", "Feet"), ("ft", "Feet"),
    ("fixed", "Fixed"),
)

_JOB_PROMPT = (
    "To create a rental job order in TRAMS, please provide:\n\n"
    "1. **Customer / Client Name** (e.g., Sample Client)\n"
    "2. **Vehicle / Asset** *(plate, name, or number, e.g., AB12CD3456, Express 12674, or TRK-104)*\n"
    "3. **Implement / Attachment** *(optional — e.g., Plough Unit, Loader Bucket, Rail Wagon)*\n"
    "4. **Unit Type & Quantity** *(e.g., 4 Hours, 3 Acres, 2 Trips)*\n"
    "5. **Rate per Unit (INR)** *(e.g., 1200; auto-filled if a matching rate card exists)*\n\n"
    "Once you share these details, I will show an orange confirmation card to review and save!"
)

_MAINT_PROMPT = (
    "To log a vehicle or implement maintenance record in TRAMS, please provide:\n\n"
    "1. **Vehicle / Asset Number or Implement** (e.g., TRK-104, Express 12674, or Loader Bucket)\n"
    "2. **Maintenance Type** *(e.g., Oil Change, Filter Change, Tyre Service, Full Service)*\n"
    "3. **Service Reading** *(optional km or hours, e.g., 14900)*\n"
    "4. **Next Due Reading & Service Center** *(optional, must be >= service reading)*\n\n"
    "Once you share these details, I will show an orange confirmation card to review and save!"
)


def _extract_dates_iso_or_dmy(text: str) -> tuple[list[str], str]:
    """Extracts YYYY-MM-DD and Indian DD/MM/YYYY or DD-MM-YYYY dates normalized to ISO."""
    found: list[str] = []
    cleaned = text or ""
    for m in re.finditer(r"\b(20\d{2}-\d{2}-\d{2})\b", cleaned):
        found.append(m.group(1))
    cleaned = re.sub(r"\b20\d{2}-\d{2}-\d{2}\b", " ", cleaned)
    for m in re.finditer(r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b", cleaned):
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            found.append(f"{y:04d}-{mo:02d}-{d:02d}")
    cleaned = re.sub(r"\b\d{1,2}[/-]\d{1,2}[/-]20\d{2}\b", " ", cleaned)
    return found, cleaned


def try_job_update(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    words: set[str],
    veh_plate: str | None,
    date_args: dict[str, str],
    permitted: set[str],
    started: float,
    tool_resp_fn,
    ctx_job_key: str | None = None,
) -> AiChatTurnResponse | None:
    if "update_job" not in permitted:
        return None
    if words & {"payment", "payments", "expense", "expenses", "salary", "rate", "maintenance"}:
        return None

    text = req.message or ""
    job_key_m = re.search(r"\b(JOB-\d+)\b", text, re.IGNORECASE)
    resolved_job_key = job_key_m.group(1).upper() if job_key_m else ctx_job_key
    has_upd_verb = bool(words & {"update", "edit", "change", "maathu", "maathunga", "extend", "mark"})
    has_read_cue = "?" in text or bool(words & {"detail", "details", "info", "list", "show", "view", "status", "check", "evlo", "how", "what", "give", "history"})
    if has_read_cue and not has_upd_verb:
        return None
    has_multi_kw = bool(words & {"day", "days", "naal", "completed", "cancelled", "location", "end", "hours", "reading"})
    if not ((has_upd_verb and ("job" in words or "jobs" in words or resolved_job_key)) or (resolved_job_key and has_multi_kw)):
        return None

    args: dict[str, object] = {}
    if resolved_job_key:
        args["jobKey"] = resolved_job_key

    without_job = re.sub(r"\bJOB-\d+\b", " ", text, flags=re.IGNORECASE)
    without_veh = re.sub(re.escape(veh_plate), " ", without_job, flags=re.IGNORECASE) if veh_plate else without_job
    if veh_plate and not re.search(r"\b(?:this|that|same|indha|andha)\b", text.lower()):
        args["vehicleNumber"] = veh_plate

    iso_dates, without_veh = _extract_dates_iso_or_dmy(without_veh)
    if len(iso_dates) >= 2:
        args["jobStartDate"] = iso_dates[0]
        args["jobEndDate"] = iso_dates[1]
    elif len(iso_dates) == 1:
        if words & {"to", "till", "until", "end", "extend"}:
            args["jobEndDate"] = iso_dates[0]
        else:
            args["jobStartDate"] = iso_dates[0]

    add_days_m = re.search(r"(?:add|extra|more|\+)\s*(\d{1,2})\s*(?:days?|naal)\b", without_veh, re.IGNORECASE)
    if add_days_m:
        args["addDays"] = int(add_days_m.group(1))
    elif not iso_dates:
        span_days_m = re.search(r"\b(?:to|for)?\s*(\d{1,2})\s*(?:days?|naal)\b", without_veh, re.IGNORECASE)
        if span_days_m and (words & {"extend", "multiple", "multi", "more", "extra", "day", "days"}):
            args["addDays"] = int(span_days_m.group(1))

    for st_kw, st_val in (("completed", "Completed"), ("complete", "Completed"), ("in_progress", "In_Progress"), ("scheduled", "Scheduled"), ("cancelled", "Cancelled"), ("cancel", "Cancelled")):
        if st_kw in words:
            args["jobStatus"] = st_val
            break

    start_m = re.search(r"\bstart(?:\s*reading)?\s*[:=-]?\s*(\d+(?:\.\d+)?)\b", without_veh, re.IGNORECASE)
    end_m = re.search(r"\bend(?:\s*reading)?\s*[:=-]?\s*(\d+(?:\.\d+)?)\b", without_veh, re.IGNORECASE)
    if start_m:
        s_v = float(start_m.group(1))
        args["startReading"] = int(s_v) if s_v.is_integer() else s_v
    if end_m:
        e_v = float(end_m.group(1))
        args["endReading"] = int(e_v) if e_v.is_integer() else e_v

    qty_m = re.search(
        r"(\d+(?:\.\d+)?)\s*(hours?|hrs?|hr|kilometers?|kms?|km|acres?|trips?|loads?|tons?|bags?|feet|ft)\b",
        without_veh,
        re.IGNORECASE,
    )
    if qty_m:
        q = float(qty_m.group(1))
        args["quantity"] = int(q) if q.is_integer() else q
        args["unitType"] = next((v for k, v in _UNIT_MAP if k == qty_m.group(2).lower()), "Hours")

    rate_m = re.search(r"\brate(?:\s+per\s+unit)?\s*(?:is|=|:|at)?\s*(?:rs\.?|inr|₹)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)\b", without_veh, re.IGNORECASE)
    if rate_m:
        r_v = float(rate_m.group(1).replace(",", ""))
        args["ratePerUnit"] = int(r_v) if r_v.is_integer() else r_v

    loc_m = re.search(r"\blocation\s*[:=-]?\s*([A-Za-z0-9\s,.-]{2,80}?)(?=\s+\b(?:date|status|rate|hours?|days?|completed)\b|$)", without_veh, re.IGNORECASE)
    if loc_m:
        args["workLocation"] = loc_m.group(1).strip()

    if len(args) > 0:
        return tool_resp_fn("update_job", args, lang, started)
    return None


def try_job_entry(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    words: set[str],
    veh_plate: str | None,
    date_args: dict[str, str],
    permitted: set[str],
    started: float,
    write_triggers: set[str],
    read_conflicts: set[str],
    tool_resp_fn,
    clarification_resp_fn,
) -> AiChatTurnResponse | None:
    if "create_job" not in permitted:
        return None
    if words & {"payment", "payments", "rate card", "ratecard", "status"} or ("rate" in words and ("card" in words or "cards" in words)):
        return None
    has_q = "?" in (req.message or "") or bool(words & (read_conflicts | {"report", "calculate", "calc", "evlo", "what", "how", "balance", "unpaid"}))
    if has_q and not (words & {"add", "create", "new", "insert", "podu", "pannu", "podunga", "save", "set", "record", "book"}):
        return None

    text = req.message or ""
    last_assistant = next((m.content.lower() for m in reversed(req.history) if m.role == "assistant"), "")
    in_job_followup = any(
        cue in last_assistant
        for cue in (
            "rental job order in trams",
            "before creating this job",
            "no rate card is configured",
            "only has rate cards for",
            "specify the worked quantity",
            "requires an implement",
        )
    )
    is_job_write = (words & write_triggers) and bool(words & {"job", "jobs", "rental"})
    has_unit_word = bool(words & {"hour", "hours", "hr", "hrs", "day", "days", "acre", "acres", "trip", "trips", "load", "loads", "ton", "tons"})
    is_casual_job = bool(veh_plate and has_unit_word and not has_q and not (words & {"expense", "diesel", "petrol", "toll", "salary", "maintenance", "service", "oil", "meter"}))
    if not (is_job_write or is_casual_job or in_job_followup):
        return None

    # Merge previous incomplete job turn when replying to rate/quantity/implement clarification
    effective_text = text
    if in_job_followup and not (veh_plate and has_unit_word):
        prev_users = [m.content for m in reversed(req.history) if m.role == "user"]
        for prev_u in prev_users[:3]:
            if _extract_vehicle_plate(prev_u) or re.search(r"\b(?:job|hours?|days?|trips?|acres?|loads?)\b", prev_u, re.IGNORECASE):
                effective_text = f"{prev_u} {text}".strip()
                break

    eff_veh = veh_plate or _extract_vehicle_plate(effective_text)
    imp_job_m = re.search(r"\b(IMP-\d{1,6}|EQP-\d{1,6}|IMP\d{2,6})\b", effective_text, re.IGNORECASE)
    imp_job_code = imp_job_m.group(1).upper() if imp_job_m else None
    without_veh = re.sub(re.escape(eff_veh), " ", effective_text, flags=re.IGNORECASE) if eff_veh else effective_text
    if imp_job_code:
        without_veh = re.sub(re.escape(imp_job_code), " ", without_veh, flags=re.IGNORECASE)
    iso_dates, without_dates = _extract_dates_iso_or_dmy(without_veh)
    without_dates_units = re.sub(r"\bduck[\s-]*foot\b", "          ", without_dates, flags=re.IGNORECASE)

    day_span_m = re.search(r"\b(\d{1,2})\s*(?:days?|naal)\b", without_dates_units, re.IGNORECASE)
    qty_m = re.search(
        r"(\d+(?:\.\d+)?)\s*(hours?|hrs?|hr|kilometers?|kms?|km|acres?|trips?|loads?|tons?|bags?|feet|ft)\b",
        without_dates_units,
        re.IGNORECASE,
    )
    qty: float | int | None = None
    unit_type = "Hours"
    num_days: int | None = None

    if qty_m:
        qty = float(qty_m.group(1))
        if qty.is_integer():
            qty = int(qty)
        unit_type = next((v for k, v in _UNIT_MAP if k == qty_m.group(2).lower()), "Hours")
        if day_span_m:
            num_days = int(day_span_m.group(1))
    elif day_span_m:
        d_count = int(day_span_m.group(1))
        unit_type = "Days"
        if d_count > 1:
            num_days = d_count
            qty = 1
        else:
            qty = 1

    elif re.search(r"\b(trip|load|fixed)\b", without_dates, re.IGNORECASE) and not qty_m:
        single_unit_m = re.search(r"\b(trip|load|fixed)\b", without_dates, re.IGNORECASE)
        if single_unit_m:
            qty = 1
            unit_type = next((v for k, v in _UNIT_MAP if k == single_unit_m.group(1).lower()), "Trip")

    start_m = re.search(r"\bstart(?:\s*reading)?\s*[:=-]?\s*(\d+(?:\.\d+)?)\b", without_dates, re.IGNORECASE)
    end_m = re.search(r"\bend(?:\s*reading)?\s*[:=-]?\s*(\d+(?:\.\d+)?)\b", without_dates, re.IGNORECASE)
    start_val = float(start_m.group(1)) if start_m else None
    end_val = float(end_m.group(1)) if end_m else None
    if start_val is not None and start_val.is_integer():
        start_val = int(start_val)
    if end_val is not None and end_val.is_integer():
        end_val = int(end_val)
    reading_nums = {float(v) for v in (start_val, end_val) if v is not None}

    rate_m = re.search(
        r"(?:(?:rate(?:\s+per\s+unit)?|amount|trip|price)\s*(?:is|=|:|at|rs\.?|inr|₹)?\s*(?:rs\.?|inr|₹)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)|(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:rs\.?|inr|₹)?\s*(?:rate|per\s*(?:trip|hour|acre|load|day))\b)",
        without_dates,
        re.IGNORECASE,
    )
    rate_val: float | int | None = None
    if rate_m:
        raw_r = float((rate_m.group(1) or rate_m.group(2)).replace(",", ""))
        rate_val = int(raw_r) if raw_r.is_integer() else raw_r
    else:
        all_nums = _extract_non_vehicle_numbers(without_dates)
        skip_nums = set(reading_nums)
        if qty is not None and not (in_job_followup and len(all_nums) >= 2):
            skip_nums.add(float(qty))
        elif qty is not None and re.search(r"\b\d+\s*(?:hours?|days?|trips?|acres?|loads?)\b", without_dates, re.IGNORECASE):
            skip_nums.add(float(qty))
        if num_days is not None:
            skip_nums.add(float(num_days))
        rem = [n for n in all_nums if float(n) not in skip_nums]
        if len(rem) == 1 and float(rem[0]) > 0:
            rate_val = rem[0]

    cust_clean = re.sub(
        r"\b(?:add|create|new|book|schedule|rental|job|jobs|order|orders|for|customer|client|with|on|from|to|till|until|tractor|lorry|truck|jcb|car|vehicle|rate|amount|price|per|unit|start|end|reading|today|tomorrow|yesterday|innaiku|inniku|nethu|naal|ku|la|aa|pannu|panna|podu|podunga)\b",
        " ",
        re.sub(r"\d+(?:,\d{3})*(?:\.\d+)?", " ", without_dates),
        flags=re.IGNORECASE,
    )
    cust_clean = re.sub(
        r"\b(?:hours?|hrs?|hr|days?|kilometers?|kms?|km|acres?|trips?|loads?|tons?|bags?|feet|ft|fixed)\b",
        " ",
        cust_clean,
        flags=re.IGNORECASE,
    )
    cust_clean = re.sub(r"[:,\-]+", " ", cust_clean)
    cust_clean = re.sub(r"\s+", " ", cust_clean).strip()
    cust_name = cust_clean if len(cust_clean) >= 2 else None

    if cust_name and eff_veh and qty and float(qty) > 0:
        start_d = iso_dates[0] if len(iso_dates) >= 1 else date_args.get("fromDate", req.reference_date)
        args: dict[str, object] = {
            "customerName": cust_name,
            "vehicleNumber": eff_veh,
            "jobStartDate": start_d,
            "unitType": unit_type,
            "quantity": qty,
        }
        if imp_job_code:
            args["implementName"] = imp_job_code
        if len(iso_dates) >= 2:
            args["jobEndDate"] = iso_dates[1]
        elif num_days and num_days > 1:
            args["numberOfDays"] = num_days
        if rate_val and float(rate_val) > 0:
            args["ratePerUnit"] = rate_val
        if start_val is not None:
            args["startReading"] = start_val
        if end_val is not None:
            args["endReading"] = end_val
        return tool_resp_fn("create_job", args, lang, started)

    return clarification_resp_fn(_JOB_PROMPT, lang, started)


def try_maintenance_entry(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    words: set[str],
    veh_plate: str | None,
    nums: list[float],
    date_args: dict[str, str],
    permitted: set[str],
    started: float,
    write_triggers: set[str],
    read_conflicts: set[str],
    tool_resp_fn,
    clarification_resp_fn,
) -> AiChatTurnResponse | None:
    if "create_maintenance_reading" not in permitted:
        return None
    if words & {"expense", "expenses", "selavu", "rate", "salary", "payment"}:
        return None
    has_q = "?" in (req.message or "") or bool(words & (read_conflicts | {"calculate", "calc", "due", "overdue", "evlo", "how", "what", "report", "cash", "upi", "gpay", "bank"}))
    if has_q and not (words & {"add", "create", "new", "insert", "podu", "pannu", "podunga", "save", "set", "record", "log"}):
        return None

    text = req.message or ""
    last_assistant = next((m.content.lower() for m in reversed(req.history) if m.role == "assistant"), "")
    has_maint_kw = bool(
        words & {"maintenance", "maintance", "maintainance", "maintaince", "oil"}
        or ("service" in words and bool(words & {"reading", "recode", "record", "log"} | write_triggers))
    )
    is_casual_maint = bool((veh_plate or bool(re.search(r"\b(IMP-\d+|kalappai|rotator)\b", text, re.IGNORECASE))) and has_maint_kw and not has_q)
    if not ((has_maint_kw and bool(words & write_triggers)) or is_casual_maint or "maintenance record in trams" in last_assistant or "maintenance reading in trams" in last_assistant):
        return None

    low = text.lower()
    next_m = re.search(r"next\s*(?:due|service)?\s*(?:reading)?\s*(?:is|=|:)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low)
    next_val = float(next_m.group(1).replace(",", "")) if next_m else None
    if next_val is not None and next_val.is_integer():
        next_val = int(next_val)

    svc_m = re.search(r"(?:service\s*)?reading\s*(?:is|=|:)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)", low)
    svc_val: float | int | None = None
    if svc_m:
        parsed_s = float(svc_m.group(1).replace(",", ""))
        svc_val = int(parsed_s) if parsed_s.is_integer() else parsed_s
    elif nums:
        rem = [n for n in nums if next_val is None or float(n) != float(next_val)]
        if rem:
            svc_val = rem[0]

    imp_m = re.search(r"\b(IMP-\d+|\d+\s*kalappai|kalappai|rotator|breaker|cultivator|rotavator)\b", text, re.IGNORECASE)
    imp_name = imp_m.group(1).strip() if (imp_m and not veh_plate) else None

    maint_name = (
        "Oil Change" if "oil" in words
        else ("Filter Change" if "filter" in words
        else ("Tyre Service" if words & {"tyre", "tire"}
        else ("Full Engine Service" if "full" in words else "Service")))
    )

    if (veh_plate or imp_name) and (
        (svc_val is not None and float(svc_val) >= 0)
        or bool(words & {"oil", "filter", "tyre", "tire", "full"})
        or ("recode" in words or "record" in words)
    ):
        args: dict[str, object] = {
            "maintenanceTypeName": maint_name,
            "serviceDate": date_args.get("fromDate", req.reference_date),
        }
        if veh_plate:
            args["vehicleNumber"] = veh_plate
        elif imp_name:
            args["implementName"] = imp_name
        if svc_val is not None:
            args["serviceReading"] = svc_val
        if next_val is not None:
            args["nextServiceReading"] = next_val
        return tool_resp_fn("create_maintenance_reading", args, lang, started)

    return clarification_resp_fn(_MAINT_PROMPT, lang, started)


def try_expense_update_or_delete(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    words: set[str],
    veh_plate: str | None,
    nums: list[float],
    date_args: dict[str, str],
    permitted: set[str],
    tool_resp_fn,
    started: float,
) -> AiChatTurnResponse | None:
    if not (words & {"expense", "expenses", "diesel", "petrol", "fuel", "toll", "selavu"}):
        return None

    is_delete = bool(words & {"delete", "remove", "thooku", "neeku"})
    is_update = bool(words & {"update", "edit", "change", "maathu", "maathunga"})
    if not (is_delete or is_update):
        return None

    query = "diesel" if "diesel" in words else ("petrol" if "petrol" in words else ("toll" if "toll" in words else ("fuel" if "fuel" in words else veh_plate)))
    target_date = date_args.get("fromDate")

    if is_delete and "delete_expense" in permitted and (query or target_date):
        args: dict[str, object] = {}
        if query:
            args["searchQuery"] = query
        if target_date:
            args["targetDate"] = target_date
        return tool_resp_fn("delete_expense", args, lang, started)

    if is_update and "update_expense" in permitted and len(nums) == 1 and float(nums[0]) > 0 and (query or target_date):
        args = {"amount": nums[0]}
        if query:
            args["searchQuery"] = query
        if target_date:
            args["targetDate"] = target_date
        return tool_resp_fn("update_expense", args, lang, started)

    return None
