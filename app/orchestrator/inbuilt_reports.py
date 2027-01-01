from datetime import date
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

_WRITE_WORDS = {
    "add", "create", "insert", "podu", "entry", "save", "new",
    "update", "edit", "change", "maathu", "modify", "set",
    "delete", "remove", "cancel", "clear",
}

_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

_VEHICLE_TYPES = (
    ("Backhoe Loader", ("backhoe", "jcb")),
    ("Tractor", ("tractor",)),
    ("Mini Truck", ("mini truck", "dost", "ace")),
    ("Pickup", ("pickup", "bolero")),
    ("Lorry", ("lorry",)),
    ("Truck", ("truck", "tipper")),
    ("Harvester", ("harvester",)),
    ("Trailer", ("trailer",)),
    ("Excavator", ("excavator", "hitachi", "poclain")),
    ("Crane", ("crane",)),
    ("Forklift", ("forklift",)),
    ("Generator", ("generator", "genset")),
    ("Bus", ("bus",)),
    ("Van", ("van",)),
    ("SUV", ("suv",)),
    ("Car", ("car",)),
)

_BRANDS = (
    "Ashok Leyland", "Massey Ferguson", "John Deere", "New Holland", "Indo Farm",
    "BharatBenz", "Mahindra", "Swaraj", "Sonalika", "Farmtrac", "Powertrac",
    "Kubota", "Escorts", "Eicher", "Maruti", "Suzuki", "Hyundai", "Toyota",
    "Tata", "TAFE", "VST", "Captain", "Solis", "Preet", "Kartar", "JCB",
    "Hitachi", "Komatsu", "Sany", "Volvo", "Hyva", "Force", "Bajaj",
)
_FUELS = ("Diesel", "Petrol", "CNG", "LPG", "Electric", "Hybrid")
_IMP_CATS = (
    "Spring Cultivator", "Disc Plough", "Disc Harrow", "Seed Drill",
    "kalappai", "Rotator", "Rotavator", "Cultivator", "Plough",
    "Leveler", "Sprayer", "Trailer", "Loader",
)
_PAY_MODES = ("UPI", "Cash", "Bank Transfer", "Bank", "Card", "Cheque", "NEFT", "RTGS")


def _extract_dates(text: str, words: set[str], date_args: dict[str, str], ref_str: str) -> dict[str, str]:
    iso_dates = re.findall(r"\b(20\d{2}-\d{2}-\d{2})\b", text)
    if len(iso_dates) >= 2:
        d1, d2 = sorted(iso_dates[:2])
        return {"fromDate": d1, "toDate": d2}
    if len(iso_dates) == 1:
        return {"fromDate": iso_dates[0], "toDate": iso_dates[0]}

    m_num = next((m for k, m in _MONTH_MAP.items() if k in words), None)
    yr_m = re.search(r"\b(20\d{2})\b", text)
    if m_num is not None:
        try:
            ref = date.fromisoformat(ref_str)
        except ValueError:
            ref = date.today()
        yr = int(yr_m.group(1)) if yr_m else ref.year
        last_day = 28 if m_num == 2 and yr % 4 != 0 else (29 if m_num == 2 else (30 if m_num in {4, 6, 9, 11} else 31))
        return {"fromDate": f"{yr}-{m_num:02d}-01", "toDate": f"{yr}-{m_num:02d}-{last_day:02d}"}
    return dict(date_args)


def _extract_named(patterns: tuple[str, ...], text: str) -> str | None:
    stop = {"for", "with", "and", "from", "to", "in", "on", "of", "the", "all", "report", "reports",
            "joined", "join", "combined", "custom", "unpaid", "paid", "jobs", "job", "expense",
            "expenses", "maintenance", "upi", "cash", "bank", "driver", "client", "customer",
            "vehicle", "implement", "wise", "by", "this", "month", "week", "today", "yesterday"}
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            cand = re.sub(r"[^a-zA-Z0-9\s._-]", " ", m.group(1)).strip()
            parts = []
            for w in cand.split():
                if w.lower() in stop:
                    break
                parts.append(w)
            if parts and len(" ".join(parts)) >= 2:
                return " ".join(parts[:3])
    return None


def try_resolve_unified_report_query(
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
    """Zero-token router for cross-table joined queries & filtered reports across all TRAMS tables."""
    if "query_unified_report" not in permitted:
        return None
    text = corrected_msg or req.message or ""
    low = text.lower()
    effective_write_words = _WRITE_WORDS - ({"new"} if "new holland" in low else set())
    if words & effective_write_words:
        return None

    has_joined_cue = bool(
        words & {"join", "joined", "combined", "comprehensive", "unified", "cross", "wise"}
        or re.search(r"\b(?:all\s*tables?|single\s*query|full\s*(?:joined\s*)?report|360|group\s*by|custom\s*report)\b", low)
    )
    has_report_word = bool(words & {"report", "reports", "breakdown", "statement"})
    if not (has_joined_cue or has_report_word):
        return None

    args: dict[str, object] = {}
    dates = _extract_dates(text, words, date_args, req.reference_date)
    args.update(dates)

    if veh_plate:
        args["vehicleNumber"] = veh_plate

    for label, kws in _VEHICLE_TYPES:
        if any(k in words for k in kws):
            args["vehicleTypeName"] = label
            break

    for brand in _BRANDS:
        if brand.lower() in low:
            args["brandName"] = brand
            break

    for fuel in _FUELS:
        if fuel.lower() in words:
            args["fuelTypeName"] = fuel
            break

    m_imp_code = re.search(
        r"\b((?:[0-9]?[A-Z]{2,4}|IMP|ROT)[- ]?\d{2,5}|\d+\s*kalappai|spring\s*kalappai|[a-z]+\s+rotator|[a-z]+\s+rotavator)\b",
        text,
        flags=re.IGNORECASE,
    )
    if m_imp_code:
        cand_imp = re.sub(r"\s+", " ", m_imp_code.group(1)).strip()
        if not re.match(r"^(?:JOB|RS|INR|KM|HR|FY)\b", cand_imp, re.IGNORECASE) and cand_imp.lower() not in {"list rotator", "show rotator", "all rotator", "my rotator", "for rotator", "the rotator", "this rotator"}:
            args["implementName"] = cand_imp

    for cat in _IMP_CATS:
        if cat.lower() in words and "implementName" not in args:
            args["implementCategory"] = cat
            break
        elif cat.lower() in words and cat.lower() not in str(args.get("implementName", "")).lower():
            args["implementCategory"] = cat
            break

    cust = _extract_named(
        (
            r"(?:client|customer)\s+(?!details\b|unpaid\b|report\b|wise\b|not\b|all\b|list\b)([a-z][a-z\s]{1,30})",
            r"\b([a-z]{2,20})\s+(?:client|customer)\b",
        ),
        text,
    )
    if cust:
        args["customerName"] = cust

    crew = _extract_named(
        (
            r"(?:driver|crew|loader|operator|helper)\s+(?!wise\b|report\b|payroll\b|list\b|role\b)([a-z][a-z\s]{1,30})",
            r"\b([a-z]{2,20})\s+(?:driver|loader|operator)\b",
        ),
        text,
    )
    if crew:
        args["crewName"] = crew

    for role_kw, role_val in (("loader", "Loader"), ("unloader", "Loader"), ("operator", "Operator"), ("helper", "Helper"), ("driver", "Driver")):
        if role_kw in words and "crewName" not in args:
            args["roleName"] = role_val
            break

    m_job = re.search(r"\b(JOB-\d+)\b", text, flags=re.IGNORECASE)
    if m_job:
        args["jobKey"] = m_job.group(1).upper()

    for mode in _PAY_MODES:
        if re.search(rf"\b{re.escape(mode)}\b", text, flags=re.IGNORECASE):
            args["paymentMode"] = mode
            break

    if words & {"unpaid", "pending", "due", "bakki"} or ("not" in words and words & {"paid", "payed"}):
        args["paymentStatus"] = "unpaid"
    elif "partial" in words or "partially" in words:
        args["paymentStatus"] = "partial"
    elif "paid" in words and not (words & {"payroll", "payout"}):
        args["paymentStatus"] = "paid"

    if words & {"diesel", "petrol", "fuel"} and not args.get("fuelTypeName"):
        args["expenseCategory"] = "Fuel"
    elif "toll" in words:
        args["expenseCategory"] = "Toll"

    loc = _extract_named((r"(?:location|site|village|at)\s+([a-z][a-z\s]{1,25})",), text)
    if loc:
        args["workLocation"] = loc

    # Determine groupBy
    group_by = "none"
    if re.search(r"(?:group\s*by\s*client|group\s*by\s*customer|client\s*wise|customer\s*wise|by\s*client|by\s*customer)", low):
        group_by = "client"
    elif re.search(r"(?:group\s*by\s*vehicle|vehicle\s*wise|by\s*vehicle)", low):
        group_by = "vehicle"
    elif re.search(r"(?:group\s*by\s*(?:driver|crew)|driver\s*wise|crew\s*wise|by\s*driver|by\s*crew)", low):
        group_by = "driver"
    elif re.search(r"(?:group\s*by\s*implement|implement\s*wise|by\s*implement)", low):
        group_by = "implement"
    elif re.search(r"(?:group\s*by\s*category|category\s*wise|by\s*category)", low):
        group_by = "category"
    elif re.search(r"(?:group\s*by\s*date|date\s*wise|day\s*wise|by\s*date)", low):
        group_by = "date"
    if group_by != "none":
        args["groupBy"] = group_by

    # Determine reportType
    if has_joined_cue and (len(args) == 0 or "joined" in words or "join" in words or "combined" in words or "comprehensive" in words or "tables" in words or "table" in words):
        rep_type = "comprehensive"
    elif args.get("paymentStatus") == "unpaid" and not (words & {"expense", "expenses", "maintenance", "profit"}):
        rep_type = "unpaid"
    elif words & {"profit", "loss", "margin"}:
        rep_type = "profit"
    elif words & {"maintenance", "maintance", "service"} and not (words & {"job", "jobs", "client", "expense", "expenses"}):
        rep_type = "maintenance"
    elif words & {"expense", "expenses"} and not (words & {"job", "jobs", "client", "maintenance", "maintance", "profit", "revenue"}):
        rep_type = "expenses"
    elif group_by in {"client", "vehicle", "driver", "implement"}:
        rep_type = "crew" if group_by == "driver" else group_by
    elif words & {"payment", "payments", "collection", "collections"} and not (words & {"job", "jobs"}):
        rep_type = "payments"
    else:
        rep_type = "comprehensive"
    args["reportType"] = rep_type

    filter_keys = {
        k for k in args.keys()
        if k not in {"reportType", "groupBy", "fromDate", "toDate"}
    }
    is_legacy_simple_report = (
        not has_joined_cue
        and len(filter_keys) == 0
        and bool(words & {"financial", "training", "dashboard", "payroll", "utilization", "expense", "expenses", "outstanding"})
    )
    if is_legacy_simple_report:
        return None
    if not has_joined_cue and len(filter_keys) == 0 and not dates:
        return None

    elapsed = max(1, int((time.perf_counter() - started) * 1000))
    return AiChatTurnResponse(
        status="tool_calls",
        reply="",
        detected_language=lang.detected_language,
        tool_calls=[AiToolCall(call_id="local_inbuilt_1", tool_name="query_unified_report", arguments=args)],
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
