import re

from app.language.normalizer import LanguageAnalysis
from app.orchestrator.local_learner import _extract_non_vehicle_numbers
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
    "1. **Customer / Client Name** (e.g., Murugan)\n"
    "2. **Tractor / Vehicle** *(plate or model, e.g., TN36AB8461 or TN56)*\n"
    "3. **Implement** *(if the vehicle uses an implement — e.g., kalappai / IMP-0001)*\n"
    "4. **Unit Type & Quantity** *(e.g., 4 Hours, 3 Acres, 2 Trips)*\n"
    "5. **Rate per Unit (INR)** *(e.g., 1200; auto-filled if a matching rate card exists)*\n\n"
    "Once you share these details, I will show an orange confirmation card to review and save!"
)

_MAINT_PROMPT = (
    "To log a vehicle maintenance reading in TRAMS, please provide:\n\n"
    "1. **Vehicle Number** (e.g., TN36AB8461)\n"
    "2. **Maintenance Type** *(e.g., Oil Change, Filter Replacement, Service)*\n"
    "3. **Service Reading** *(km or hours, e.g., 14900)*\n"
    "4. **Next Due Reading & Provider** *(optional, e.g., next 15500)*\n\n"
    "Once you share these details, I will show an orange confirmation card to review and save!"
)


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
    if words & {"payment", "payments", "rate card", "status"} or ("rate" in words and "card" in words):
        return None
    if (words & read_conflicts) and not (words & write_triggers):
        return None

    text = req.message or ""
    last_assistant = next((m.content.lower() for m in reversed(req.history) if m.role == "assistant"), "")
    is_job_write = (words & write_triggers) and bool(words & {"job", "jobs", "rental"})
    if not (is_job_write or "rental job order in trams" in last_assistant):
        return None

    without_veh = re.sub(re.escape(veh_plate), " ", text, flags=re.IGNORECASE) if veh_plate else text
    qty_m = re.search(
        r"(\d+(?:\.\d+)?)\s*(hours?|hrs?|hr|days?|kilometers?|kms?|km|acres?|trips?|loads?|tons?|bags?|feet|ft)\b",
        without_veh,
        re.IGNORECASE,
    )
    qty = float(qty_m.group(1)) if qty_m else None
    if qty is not None and qty.is_integer():
        qty = int(qty)
    unit_token = qty_m.group(2).lower() if qty_m else ""
    unit_type = next((v for k, v in _UNIT_MAP if k == unit_token), "Hours")

    rate_m = re.search(
        r"(?:rate(?:\s+per\s+unit)?\s*(?:is|=|:|at)?\s*(?:rs\.?|inr|₹)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)|(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:rs\.?|inr|₹)?\s*rate\b)",
        without_veh,
        re.IGNORECASE,
    )
    rate_val: float | int | None = None
    if rate_m:
        raw_r = float((rate_m.group(1) or rate_m.group(2)).replace(",", ""))
        rate_val = int(raw_r) if raw_r.is_integer() else raw_r
    else:
        all_nums = _extract_non_vehicle_numbers(without_veh)
        rem = [n for n in all_nums if qty is None or float(n) != float(qty)]
        if len(rem) == 1 and float(rem[0]) > 0:
            rate_val = rem[0]

    cust_clean = re.sub(
        r"\b(?:add|create|new|book|schedule|rental|job|jobs|order|orders|for|customer|client|with|on|tractor|lorry|truck|jcb|car|vehicle|rate|per|unit|today|tomorrow|yesterday|innaiku|inniku|nethu|ku|la|aa|pannu|panna|podu|podunga)\b",
        " ",
        re.sub(r"\d+(?:,\d{3})*(?:\.\d+)?", " ", without_veh),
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

    if cust_name and veh_plate and qty and float(qty) > 0:
        args: dict[str, object] = {
            "customerName": cust_name,
            "vehicleNumber": veh_plate,
            "jobStartDate": date_args.get("fromDate", req.reference_date),
            "unitType": unit_type,
            "quantity": qty,
        }
        if rate_val and float(rate_val) > 0:
            args["ratePerUnit"] = rate_val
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
    if (words & read_conflicts) and not (words & write_triggers):
        return None

    text = req.message or ""
    last_assistant = next((m.content.lower() for m in reversed(req.history) if m.role == "assistant"), "")
    has_maint_kw = bool(words & {"maintenance", "oil"} or ("service" in words and ("reading" in words or words & write_triggers)))
    if not ((has_maint_kw and (words & write_triggers)) or "maintenance reading in trams" in last_assistant):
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
        svc_val = rem[0] if rem else nums[0]

    maint_name = "Oil Change" if "oil" in words else ("Filter Change" if "filter" in words else ("Tyre Service" if words & {"tyre", "tire"} else "Service"))

    if veh_plate and svc_val is not None and float(svc_val) >= 0:
        args: dict[str, object] = {
            "vehicleNumber": veh_plate,
            "maintenanceTypeName": maint_name,
            "serviceDate": date_args.get("fromDate", req.reference_date),
            "serviceReading": svc_val,
        }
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
