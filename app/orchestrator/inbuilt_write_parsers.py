import re
import time

from app.language.fuzzy_corrector import correct_words
from app.language.normalizer import LanguageAnalysis
from app.ocr.asset_cracker import enrich_multi_asset_extraction
from app.ocr.rto_decoder import normalize_fuel_combination
from app.orchestrator.inbuilt_ops_parsers import (
    try_expense_update_or_delete,
    try_job_entry,
    try_job_update,
    try_maintenance_entry,
)
from app.orchestrator.local_learner import _extract_non_vehicle_numbers
from app.schemas import (
    AiChatTurnRequest,
    AiChatTurnResponse,
    AiRagCitation,
    AiToolCall,
    AiUsageMetrics,
)

_WRITE_TRIGGERS = {
    "add", "create", "new", "insert", "podu", "pannu", "podunga", "save", "set", "record",
    "pay", "settle", "give", "register", "onboard", "enter", "log", "kodunga",
    "kodutharu", "vandhuchu", "vanthuchu", "vaangiten",
}
_EXPLICIT_MUTATE_VERBS = {
    "add", "create", "new", "insert", "podu", "pannu", "podunga", "save", "set", "setup",
    "record", "register", "onboard", "update", "edit", "change", "maathu", "maathunga", "modify",
}
_READ_CONFLICTS = {
    "list", "show", "view", "get", "search", "find", "display", "all", "count",
    "summary", "report", "reports", "history", "status", "check", "pending", "unsettled",
    "calculate", "calc", "calculation", "formula", "profit", "loss", "margin",
    "what", "how", "why", "when", "where", "who", "which", "evlo", "eppadi", "epdi",
    "yaar", "enna", "due", "overdue", "unpaid", "bakki", "balance", "detail", "details", "info",
    "statement", "outstanding", "receivable", "receivables", "joined", "join", "combined",
    "matched", "match", "existing", "available", "irukka", "iruku", "sollu", "sollunga", "kaattu", "kaattunga", "paaru",
}


_EXPENSE_KEYWORDS = {
    "diesel", "petrol", "fuel", "toll", "expense", "expenses", "selavu", "kharch", "kharcha",
    "tyre", "tire", "puncture", "repair", "grease", "food", "tea", "snacks", "spare", "oil", "blade",
}


def _has_question_or_read_intent(text: str, words: set[str]) -> bool:
    return "?" in (text or "") or bool(words & _READ_CONFLICTS)


def _is_read_question_not_write(text: str, words: set[str]) -> bool:
    """Prevents read queries like 'give salary details' or 'payment list?' from triggering write intake."""
    return _has_question_or_read_intent(text, words) and not (words & _EXPLICIT_MUTATE_VERBS)

_USER_ROLE_ALIASES = (
    ("load and unload", "Loader/Unloader"),
    ("loading and unloading", "Loader/Unloader"),
    ("load/unload", "Loader/Unloader"),
    ("loader/unloader", "Loader/Unloader"),
    ("unloader", "Loader/Unloader"),
    ("loader", "Loader/Unloader"),
    ("client/customer", "Client/Customer"),
    ("customer", "Client/Customer"),
    ("client", "Client/Customer"),
    ("driver", "Driver"),
    ("operator", "Operator"),
    ("helper", "Helper"),
    ("conductor", "Conductor"),
    ("owner", "Owner"),
)

_SALARY_BASIS_MAP = (
    ("percentage", "Percentage_Of_Job_Amount"),
    ("percent", "Percentage_Of_Job_Amount"),
    ("%", "Percentage_Of_Job_Amount"),
    ("monthly", "Monthly_Fixed"),
    ("month", "Monthly_Fixed"),
    ("daily", "Daily_Wage"),
    ("per day", "Daily_Wage"),
    ("day", "Daily_Wage"),
    ("per hour", "Per_Hour"),
    ("hourly", "Per_Hour"),
    ("hour", "Per_Hour"),
    ("per km", "Per_Km"),
    ("per trip", "Per_Trip"),
    ("per ton", "Per_Ton"),
    ("per bag", "Per_Bag"),
    ("per acre", "Per_Acre"),
    ("fixed per job", "Fixed_Per_Job"),
    ("fixed", "Fixed_Per_Job"),
)

_USER_PROMPT = (
    "To add a new user / member in TRAMS, please provide:\n\n"
    "1. **Full Name** (e.g., Alex Carter, Jordan Lee, Sam Patel)\n"
    "2. **Role** *(Client/Customer, Driver, Loader/Unloader, Operator, Helper, Conductor, or Owner)*\n"
    "3. **Mobile Number** (10-digit phone number)\n"
    "4. **Email & Address** *(optional — email is auto-generated if omitted)*\n"
    "5. **Driver License No / Expiry** *(optional — when adding a Driver)*\n\n"
    "Once you share these details, I will show an orange confirmation card to review and save!"
)

_EXPENSE_PROMPT = (
    "To add an expense in TRAMS, please provide:\n\n"
    "1. **Title** (e.g., Fuel Fill, Toll Fee, Tyre Repair)\n"
    "2. **Category** *(Fuel, Maintenance, Toll, Food, Office, Other)*\n"
    "3. **Amount (INR)** *(e.g., 2500)*\n"
    "4. **Vehicle / Asset Number** *(optional — or leave as General)*\n"
    "5. **Payment Mode & Date** *(Cash, UPI, Bank Transfer, Card; defaults to today)*\n\n"
    "Once you share these details, I will show an orange confirmation card to review and save!"
)

_PAYMENT_PROMPT = (
    "To record a job payment in TRAMS, please provide:\n\n"
    "1. **Job Key or Customer Name** (e.g., JOB-0001 or Sample Client)\n"
    "2. **Collected Amount (INR)** *(e.g., 5000)*\n"
    "3. **Payment Method** *(Cash, UPI, Bank Transfer, Card, Cheque)*\n"
    "4. **Settlement Status** *(Partially_Paid or Fully_Paid; optional discount)*\n\n"
    "Once you share these details, I will show an orange confirmation card to review and save!"
)

_SALARY_CONFIG_PROMPT = (
    "To configure a salary / wage rule in TRAMS, please provide:\n\n"
    "1. **Staff Name or Role** *(e.g., Driver Alex, Loader Sam, or Role-wide)*\n"
    "2. **Salary Basis** *(Daily_Wage, Monthly_Fixed, Per_Hour, Per_Trip, Per_Km, Per_Ton, Percentage_Of_Job_Amount, Fixed_Per_Job)*\n"
    "3. **Rate / Amount** *(INR or %, e.g., 800)*\n"
    "4. **Default Bata / Allowance** *(optional, in INR)*\n"
    "5. **Vehicle / Effective Date** *(optional)*\n\n"
    "Once you share these details, I will show an orange confirmation card to review and save!"
)

_SALARY_PAYOUT_PROMPT = (
    "To record a crew salary / wage payout, please provide:\n\n"
    "1. **Driver / Loader / Staff Name** (e.g., Alex or Sam)\n"
    "2. **Transaction Type** *(Salary, Bonus, Withdrawal, or Fine)*\n"
    "3. **Amount (INR)** *(e.g., 1500)*\n"
    "4. **Incentive / Bata (INR)** *(optional, e.g., 200)*\n\n"
    "Once you share these details, I will show an orange confirmation card to review and save!"
)


def _clarification_resp(
    reply: str,
    lang: LanguageAnalysis,
    started: float,
) -> AiChatTurnResponse:
    elapsed = max(1, int((time.perf_counter() - started) * 1000))
    return AiChatTurnResponse(
        status="clarification",
        reply=reply,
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


def _tool_resp(
    tool_name: str,
    args: dict[str, object],
    lang: LanguageAnalysis,
    started: float,
) -> AiChatTurnResponse:
    elapsed = max(1, int((time.perf_counter() - started) * 1000))
    return AiChatTurnResponse(
        status="tool_calls",
        reply="",
        detected_language=lang.detected_language,
        tool_calls=[AiToolCall(call_id="local_inbuilt_1", tool_name=tool_name, arguments=args)],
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


def _extract_payment_mode(words: set[str]) -> str:
    if "upi" in words or "gpay" in words or "phonepe" in words or "paytm" in words:
        return "UPI"
    if "bank" in words or "neft" in words or "imps" in words or "rtgs" in words or "transfer" in words:
        return "Bank Transfer"
    if "card" in words:
        return "Card"
    if "cheque" in words or "check" in words:
        return "Cheque"
    return "Cash"


def _detect_user_role(text: str) -> str | None:
    low = (text or "").lower()
    for alias, canonical in _USER_ROLE_ALIASES:
        if re.search(rf"\b{re.escape(alias)}\b", low):
            return canonical
    return None


def _clean_person_name(raw: str) -> str | None:
    cleaned = re.sub(
        r"\b(?:add|create|new|register|onboard|user|member|client|customer|driver|loader|unloader|loading|unloading|and|load|unload|operator|helper|conductor|owner|with|for|role|name|phone|mobile|mob|ph|number|no|email|mail|address|license|licence|ku|aa|la|da|pa|sir|bro|please|pls|pannu|panna|podu|podunga|kodunga)\b",
        " ",
        raw,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[:,\-]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned if len(cleaned) >= 2 else None


def _try_user_entry(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    words: set[str],
    permitted: set[str],
    started: float,
) -> AiChatTurnResponse | None:
    if "create_user" not in permitted:
        return None
    if words & {"rate", "job", "jobs", "expense", "expenses", "salary", "wage", "wages", "bata", "payout", "payment", "payments", "maintenance", "service", "meter"}:
        return None

    text = req.message or ""
    role = _detect_user_role(text)
    last_assistant = next((m.content.lower() for m in reversed(req.history) if m.role == "assistant"), "")
    answering_user_prompt = "user / member in trams" in last_assistant
    has_phone_10 = bool(re.search(r"(?:\+?91[\s-]?)?(?:[6-9]\d{4}[\s-]?\d{5}|[6-9]\d{9})\b", text))

    is_user_write = (words & _WRITE_TRIGGERS) and (role is not None or "user" in words or "member" in words or "staff" in words)
    is_casual_user = (role is not None) and has_phone_10 and not _has_question_or_read_intent(text, words)
    if _is_read_question_not_write(text, words):
        return None
    if not (is_user_write or is_casual_user or answering_user_prompt):
        return None

    phone_match = re.search(r"(?:phone|mobile|mob|ph|number|no)?\s*[:=-]?\s*(?:\+?91[\s-]?)?([6-9]\d{4}[\s-]?\d{5}|[6-9]\d{9})\b", text, re.IGNORECASE)
    phone_no = re.sub(r"\D", "", phone_match.group(1)) if phone_match else None
    bad_phone_match = None if phone_no else re.search(r"(?:phone|mobile|mob|ph|number|no)\s*[:=-]?\s*(\d{4,15})\b", text, re.IGNORECASE)
    raw_phone = phone_no or (bad_phone_match.group(1) if bad_phone_match else None)
    email_match = re.search(r"\b([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b", text)
    email = email_match.group(1) if email_match else None
    lic_match = re.search(
        r"\blicen[cs]e(?:\s*(?:no|number))?\s*[:=-]?\s*([A-Z0-9][A-Z0-9\s-]{4,48}[A-Z0-9])(?=\s+(?:phone|mobile|mob|email|mail|address|expiry)\b|[,;\n]|$)",
        text,
        re.IGNORECASE,
    )
    license_no = re.sub(r"\s+", " ", lic_match.group(1)).strip() if lic_match else None

    stripped = text
    if phone_match:
        stripped = stripped.replace(phone_match.group(0), " ")
    elif bad_phone_match:
        stripped = stripped.replace(bad_phone_match.group(0), " ")
    if email:
        stripped = stripped.replace(email, " ")
    if lic_match:
        stripped = stripped.replace(lic_match.group(0), " ")

    addr_match = re.search(r"\baddress\s*[:=-]\s*([^\n,;]+)", stripped, re.IGNORECASE)
    address = addr_match.group(1).strip() if addr_match else None
    if addr_match:
        stripped = stripped.replace(addr_match.group(0), " ")

    name_explicit = re.search(r"\bname\s*[:=-]\s*([A-Za-z][A-Za-z\s.]{1,40})(?=\s+\b(?:role|phone|mobile|email|address|license)\b|[,;\n]|$)", stripped, re.IGNORECASE)
    name = _clean_person_name(name_explicit.group(1)) if name_explicit else None
    if not name:
        lines = [re.sub(r"^\s*[1-5][.)]\s*", "", ln).strip() for ln in stripped.splitlines() if ln.strip()]
        if answering_user_prompt and lines:
            name = _clean_person_name(lines[0]) or (lines[0].strip() if len(lines[0].strip()) >= 2 else None)
        else:
            name = _clean_person_name(stripped)

    if name and raw_phone and role:
        args: dict[str, object] = {"name": name, "roleName": role, "phoneNo": raw_phone}
        if email:
            args["email"] = email
        if address:
            args["address"] = address
        if license_no:
            args["licenseNo"] = license_no.upper()
        return _tool_resp("create_user", args, lang, started)

    return _clarification_resp(_USER_PROMPT, lang, started)


def _try_salary_entry(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    words: set[str],
    nums: list[float],
    permitted: set[str],
    started: float,
) -> AiChatTurnResponse | None:
    if not (words & {"salary", "wage", "wages", "bata", "bonus", "withdrawal", "advance", "fine", "payout"}):
        return None
    if _is_read_question_not_write(req.message or "", words):
        return None

    text = req.message or ""
    low = text.lower()
    last_assistant = next((m.content.lower() for m in reversed(req.history) if m.role == "assistant"), "")

    basis = next((val for key, val in _SALARY_BASIS_MAP if re.search(rf"(?:^|\s|\d){re.escape(key)}(?:\s|$)", low) or (key == "%" and "%" in low)), None)
    is_config = bool(words & {"config", "rule", "rules", "basis"} or basis or "salary / wage rule" in last_assistant)

    if is_config and "create_salary_config" in permitted:
        role = _detect_user_role(text) or "Driver"
        is_temp_override = bool(words & {"override", "temporary", "temp"})
        eff_to_m = re.search(r"(?:to|till|until|effective\s*to)\s*(?:date)?\s*[:=-]?\s*(\d{4}-\d{2}-\d{2})\b", low)
        eff_to = eff_to_m.group(1) if eff_to_m else None
        text_no_dates = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", text)
        safe_nums = _extract_non_vehicle_numbers(text_no_dates)
        bata_m = re.search(r"(?:bata|allowance)\s*(?:is|=|:)?\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*bata\b", text_no_dates.lower())
        bata_val = float(bata_m.group(1) or bata_m.group(2)) if bata_m else None
        remaining_nums = [n for n in safe_nums if bata_val is None or float(n) != bata_val]
        amt = remaining_nums[0] if remaining_nums else (safe_nums[0] if safe_nums else None)

        crew_clean = re.sub(
            r"\b(?:set|add|create|configure|salary|wage|wages|config|rule|basis|for|to|till|until|from|with|and|daily|monthly|per|day|hour|km|trip|ton|bag|acre|percent|percentage|fixed|bata|allowance|temporary|temp|override|effective|driver|loader|unloader|operator|helper|conductor|ku|aa|pannu|panna|podu|podunga)\b",
            " ",
            re.sub(r"\d+(?:,\d{3})*(?:\.\d+)?%?", " ", text_no_dates),
            flags=re.IGNORECASE,
        )
        crew_name = re.sub(r"[:,\-]+", " ", crew_clean)
        crew_name = re.sub(r"\s+", " ", crew_name).strip()
        crew_name = crew_name if len(crew_name) >= 2 else None

        if basis and amt and float(amt) > 0 and (crew_name or role):
            args: dict[str, object] = {"roleName": role, "salaryBasis": basis, "salaryAmount": amt}
            if crew_name:
                args["crewName"] = crew_name
            if bata_val is not None:
                args["defaultBata"] = bata_val
            if is_temp_override:
                args["isTemporaryOverride"] = True
            if eff_to:
                args["effectiveTo"] = eff_to
            return _tool_resp("create_salary_config", args, lang, started)

        if words & _WRITE_TRIGGERS or "salary / wage rule" in last_assistant:
            return _clarification_resp(_SALARY_CONFIG_PROMPT, lang, started)

    casual_payout_kw = bool(words & {"salary", "bata", "bonus", "withdrawal", "advance", "fine"})
    is_payout_req = bool(
        (words & _WRITE_TRIGGERS)
        or (casual_payout_kw and nums and not _has_question_or_read_intent(text, words) and not (words & {"config", "rule", "rules"}))
        or "salary / wage payout" in last_assistant
    )
    if not is_payout_req:
        return None
    if _is_read_question_not_write(text, words):
        return None
    if "settle_crew_payout" not in permitted:
        return None

    tx_type = "Bonus" if "bonus" in words else ("Withdrawal" if ("withdrawal" in words or "advance" in words) else ("Fine" if "fine" in words else "Salary"))
    bata_m = re.search(r"(?:plus|with)?\s*(\d+(?:\.\d+)?)\s*(?:bata|incentive)|(?:bata|incentive)\s*(?:is|=|:)?\s*(\d+(?:\.\d+)?)", low)
    bata_val = float(bata_m.group(1) or bata_m.group(2)) if bata_m else None
    remaining = [n for n in nums if bata_val is None or float(n) != bata_val]
    amt = remaining[0] if remaining else (nums[0] if nums else None)

    crew_clean = re.sub(
        r"\b(?:settle|pay|add|create|give|record|salary|wage|wages|payout|bata|incentive|bonus|withdrawal|advance|fine|driver|loader|unloader|operator|helper|conductor|for|to|with|and|plus|ku|aa|kodunga|podu|pannu|panna|podunga)\b",
        " ",
        re.sub(r"\d+(?:,\d{3})*(?:\.\d+)?", " ", text),
        flags=re.IGNORECASE,
    )
    crew_name = re.sub(r"[:,\-]+", " ", crew_clean)
    crew_name = re.sub(r"\s+", " ", crew_name).strip()
    crew_name = crew_name if len(crew_name) >= 2 else None

    if crew_name and amt and float(amt) > 0:
        args = {"crewName": crew_name, "amount": amt, "transactionType": tx_type}
        if bata_val is not None:
            args["incentive"] = bata_val
        return _tool_resp("settle_crew_payout", args, lang, started)

    return _clarification_resp(_SALARY_PAYOUT_PROMPT, lang, started)


def _try_payment_entry(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    words: set[str],
    nums: list[float],
    permitted: set[str],
    started: float,
) -> AiChatTurnResponse | None:
    if "record_job_payment" not in permitted:
        return None
    if words & ({"salary", "wage", "bata", "bonus", "day", "days", "naal", "extend", "location", "completed", "cancelled", "hours", "hrs", "reading", "start", "end"} | _EXPENSE_KEYWORDS):
        return None
    if _is_read_question_not_write(req.message or "", words):
        return None

    text = req.message or ""
    last_assistant = next((m.content.lower() for m in reversed(req.history) if m.role == "assistant"), "")
    pay_cue_words = {"payment", "payments", "collect", "collected", "received", "vanthuchu", "vandhuchu", "kodutharu", "vaangiten", "paid", "got", "discount", "upi", "gpay", "phonepe", "paytm", "cash", "cheque"}
    has_pay_word = bool(words & pay_cue_words)
    job_key_m = re.search(r"\b(JOB-\d+)\b", text, re.IGNORECASE)
    if not (has_pay_word or "job payment in trams" in last_assistant):
        return None
    if not (
        words & (_WRITE_TRIGGERS | {"received", "vanthuchu", "vandhuchu", "kodutharu", "vaangiten", "collect", "paid", "got"})
        or (job_key_m and has_pay_word and nums)
        or "job payment in trams" in last_assistant
    ):
        return None

    without_job = re.sub(r"\bJOB-\d+\b", " ", text, flags=re.IGNORECASE)
    disc_m = re.search(
        r"\bdiscount\s*(?:is|=|:|of)?\s*(?:rs\.?|inr|₹)?\s*(\d+(?:,\d{3})*(?:\.\d+)?)\b",
        without_job,
        re.IGNORECASE,
    )
    disc_val = float(disc_m.group(1).replace(",", "")) if disc_m else None
    if disc_val is not None and disc_val.is_integer():
        disc_val = int(disc_val)
    pay_text = re.sub(re.escape(disc_m.group(0)), " ", without_job) if disc_m else without_job
    pay_nums = _extract_non_vehicle_numbers(pay_text)
    amt = pay_nums[0] if pay_nums else (nums[0] if nums else None)
    payment_mode = _extract_payment_mode(words)
    settlement = "Fully_Paid" if words & {"full", "fully", "complete", "completed", "settled", "clear"} else "Partially_Paid"

    cust_clean = re.sub(
        r"\b(?:add|create|record|enter|collect|collected|received|vanthuchu|vandhuchu|kodutharu|vaangiten|got|paid|pay|payment|payments|discount|job|full|fully|partially|partial|cash|upi|gpay|phonepe|paytm|bank|transfer|card|cheque|for|from|to|with|client|customer|ku|aa|podu|pannu|panna|podunga|amount|rs|inr)\b",
        " ",
        re.sub(r"\d+(?:,\d{3})*(?:\.\d+)?", " ", pay_text),
        flags=re.IGNORECASE,
    )
    cust_name = re.sub(r"[:,\-]+", " ", cust_clean)
    cust_name = re.sub(r"\s+", " ", cust_name).strip()
    cust_name = cust_name if len(cust_name) >= 2 else None

    if amt and float(amt) > 0 and (job_key_m or cust_name):
        args: dict[str, object] = {
            "collectedAmount": amt,
            "paymentType": payment_mode,
            "settlementStatus": settlement,
        }
        if disc_val is not None and float(disc_val) > 0:
            args["discount"] = disc_val
        if job_key_m:
            args["jobKey"] = job_key_m.group(1).upper()
        elif cust_name:
            args["customerName"] = cust_name
        return _tool_resp("record_job_payment", args, lang, started)

    return _clarification_resp(_PAYMENT_PROMPT, lang, started)


def _try_expense_entry(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    words: set[str],
    veh_plate: str | None,
    nums: list[float],
    date_args: dict[str, str],
    permitted: set[str],
    started: float,
) -> AiChatTurnResponse | None:
    if "create_expense" not in permitted:
        return None
    msg_words = correct_words(set(re.findall(r"[a-z0-9_]+", (req.message or "").lower())))
    if _is_read_question_not_write(req.message or "", msg_words):
        return None
    if msg_words & {"update", "edit", "change", "maathu", "delete", "remove", "job", "jobs", "salary", "wage", "payment", "payments", "rate"}:
        return None
    if msg_words & {"maintenance", "maintance", "service"} and not (msg_words & {"expense", "expenses", "selavu", "bill", "cash", "upi", "gpay", "bank"}):
        return None
    if re.search(r"\b(?:last|past|previous|prev)\s+\d+\s*(?:days?|weeks?|months?|years?)\b", (req.message or "").lower()) and not (msg_words & _WRITE_TRIGGERS):
        return None

    last_assistant = next((m.content.lower() for m in reversed(req.history) if m.role == "assistant"), "")
    exp_keywords = _EXPENSE_KEYWORDS
    positive = [n for n in nums if float(n) > 0]
    is_exp_write = bool((words & _WRITE_TRIGGERS) and (words & exp_keywords))
    is_casual_exp = bool((words & exp_keywords) and len(positive) == 1 and not _has_question_or_read_intent(req.message or "", words))
    if not (is_exp_write or is_casual_exp or ("expense in trams" in last_assistant and (words & exp_keywords or nums))):
        return None

    if len(positive) == 1:
        payment_mode = _extract_payment_mode(words)
        if words & {"diesel"}:
            category, title = "Fuel", "Diesel"
        elif words & {"petrol", "fuel"}:
            category, title = "Fuel", "Fuel"
        elif "toll" in words:
            category, title = "Toll", "Toll"
        elif words & {"tyre", "tire", "puncture"}:
            category, title = "Maintenance", ("Puncture" if "puncture" in words else "Tyre Repair")
        elif words & {"repair", "grease", "spare", "blade", "oil"}:
            category = "Maintenance"
            title = "Engine Oil" if "oil" in words else ("Implement Blade" if "blade" in words else "Repair")
        elif words & {"food", "tea", "snacks"}:
            category = "Food"
            title = "Tea & Snacks" if words & {"tea", "snacks"} else "Food"
        else:
            category, title = "General", "Expense"

        args: dict[str, object] = {
            "title": title,
            "amount": positive[0],
            "expenseDate": date_args.get("fromDate", req.reference_date),
            "paymentMode": payment_mode,
            "categoryName": category,
        }
        if veh_plate:
            args["vehicleNumber"] = veh_plate
        return _tool_resp("create_expense", args, lang, started)

    return _clarification_resp(_EXPENSE_PROMPT, lang, started)


_VEHICLE_PROMPT = (
    "To add a new vehicle or fleet unit in TRAMS, please provide (or upload 1-3 photos in **Meter / Vehicle / Bill**):\n\n"
    "1. **Vehicle / Asset Number or Name** (e.g., AB12CD3456, Express 12674, or TRK-104)\n"
    "2. **Vehicle Type & Brand** *(e.g., Tractor, Lorry, Train, Crane + Brand / Maker)*\n"
    "3. **Fuel Type & Meter Reading** *(Diesel/Petrol/Electric/CNG; optional current hours/km e.g., 1250)*\n\n"
    "Once shared, I will auto-fill Category, Type, Brand & Fuel and open an orange confirmation card!"
)

_IMPLEMENT_PROMPT = (
    "To add an implement in TRAMS, please share (or upload 1–3 photos in **Smart Scanner**):\n\n"
    "1. **Category** *(e.g., Rotavator, Kalappai, Spring Cultivator, Trailer)*\n"
    "2. **Name** *(e.g., Spring Cultivator)*\n"
    "3. **Ownership & Count** *(Own / Rental / Lease; optional quantity 1–20, default 1)*\n\n"
    "I'll show a confirmation card before saving."
)


def _try_asset_entry(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    words: set[str],
    veh_plate: str | None,
    permitted: set[str],
    started: float,
) -> AiChatTurnResponse | None:
    if _is_read_question_not_write(req.message or "", words):
        return None
    if words & {"rate", "job", "jobs", "expense", "expenses", "salary", "wage", "payment", "payments", "maintenance", "maintance", "service", "meter"}:
        return None
    if not (words & {"add", "create", "new", "register", "podu", "pannu", "save"}):
        return None

    low = (req.message or "").lower()
    if "create_implement" in permitted and (words & {"implement", "implements", "rotavator", "rotator", "kalappai", "kalapai", "cultivator", "plough", "trailer"}):
        cat = (
            "Rotavator" if words & {"rotavator", "rotator"}
            else ("Spring Cultivator" if "spring" in words
            else ("Trailer" if "trailer" in words
            else ("Kalappai" if words & {"kalappai", "kalapai", "cultivator", "plough"} else None)))
        )
        # Extract explicit unit count (e.g. "add 3 spring kalappai own", "count 2")
        count_val = 1
        cnt_m = re.search(r"\b(?:count|qty|quantity|x)\s*[:=]?\s*(\d{1,2})\b", low)
        if not cnt_m:
            cnt_m = re.search(r"\b(?:add|create|new|register|save)\s+(\d{1,2})\s+(?!tyne|tine|feet|ft|hp|blade)\w+", low)
        if not cnt_m:
            cnt_m = re.search(r"\b(\d{1,2})\s+(?:spring|rotavator|rotator|rotavater|rotovator|kalappai|kalapai|kalapi|cultivator|plough|trailer|implement|implements)\b", low)
        if cnt_m:
            parsed_cnt = int(cnt_m.group(1))
            if 1 <= parsed_cnt <= 20:
                count_val = parsed_cnt

        cleaned = re.sub(
            r"\b(?:add|create|new|register|implement|implements|implementation|implemantation|asset|podu|pannu|save|for|with|own|rental|lease|tractor|tracter|count|qty|quantity)\b",
            " ",
            req.message or "",
            flags=re.IGNORECASE,
        )
        if count_val > 1:
            cleaned = re.sub(rf"\b{count_val}\b", " ", cleaned, count=1)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.-")
        if cat:
            return _tool_resp(
                "create_implement",
                {
                    "implementCategory": cat,
                    "implementName": cleaned if len(cleaned) >= 3 else cat,
                    "compatibleVehicleType": "Tractor",
                    "ownershipType": "Rental" if "rental" in words else ("Lease" if "lease" in words else "Own"),
                    "count": count_val,
                },
                lang, started,
            )
        return _clarification_resp(_IMPLEMENT_PROMPT, lang, started)

    if "create_vehicle" in permitted and (words & {"vehicle", "vevhicel", "vevicel", "tractor", "lorry", "jcb", "harvester", "tipper", "ev", "car", "suv", "van", "pickup", "bus", "auto", "scooter", "train", "express", "locomotive", "loco", "rail", "railcar", "coach", "metro", "crane", "forklift", "generator", "genset"}):
        custom_asset_id = veh_plate
        if not custom_asset_id:
            cleaned_id_src = re.sub(
                r"\b(?:add|create|new|register|vehicle|vevhicel|vevicel|vehical|asset|diesel|desiel|petrol|electric|cng|lpg|gas|own|rental|lease|podu|pannu|save|with|name|number)\b",
                " ",
                req.message or "",
                flags=re.IGNORECASE,
            )
            cleaned_id_src = re.sub(r"\s+", " ", cleaned_id_src).strip()
            custom_m = re.search(
                r"\b(?:[A-Za-z][A-Za-z0-9]{1,14}[-\s]+\d{1,6}|\d{2,6}[-\s]+[A-Za-z][A-Za-z0-9]{1,14}|[A-Za-z]{2,10}-\d{1,6})\b",
                cleaned_id_src,
            )
            if custom_m:
                custom_asset_id = re.sub(r"\s+", " ", custom_m.group(0)).strip().upper()

        plate_color = "green" if ("green" in words and ("plate" in words or "number" in words or "ev" in words)) else ("black" if "black" in words and "plate" in words else ("yellow" if "yellow" in words and "plate" in words else None))
        kb_filled = enrich_multi_asset_extraction(
            {
                "meter_type": "vehicle",
                "detected_asset_kind": "vehicle",
                "plate_color": plate_color,
                "detected_text": req.message or "",
            },
            raw_ocr_hint=req.message,
            expected_kind="vehicle",
            vehicle_hint=custom_asset_id,
            image_count=1,
        )
        brand = kb_filled.get("brand_hint")
        vtype = kb_filled.get("vehicle_type_hint") or ("Train" if words & {"train", "express", "locomotive", "loco", "rail", "railcar", "coach", "metro"} else ("Crane" if "crane" in words else ("Forklift" if "forklift" in words else ("Generator" if words & {"generator", "genset"} else ("Lorry" if "lorry" in words else ("Backhoe Loader" if "jcb" in words else ("Harvester" if "harvester" in words else "Tractor")))))))
        vcat = kb_filled.get("vehicle_category_hint") or ("Rail / Train" if vtype in {"Train", "Locomotive", "Rail Coach"} else ("Industrial" if vtype in {"Crane", "Forklift", "Generator"} else ("Commercial" if vtype in {"Lorry", "Mini Truck", "Pickup", "Bus"} else vtype)))
        fuel = normalize_fuel_combination(kb_filled.get("fuel_type_hint"), context_text=req.message, plate_color=plate_color) or kb_filled.get("fuel_type_hint") or ("Electric" if vtype == "Train" and "diesel" not in words else "Diesel")
        if custom_asset_id and brand:
            model = kb_filled.get("model_hint") or ""
            if not model:
                model = re.sub(r"\b(?:add|create|new|register|vehicle|vevhicel|tractor|lorry|ev|electric|diesel|desiel|petrol|cng|lpg|gas|own|rental|podu|pannu|save|plate|green|yellow|white|black)\b", " ", req.message or "", flags=re.IGNORECASE)
                model = model.replace(custom_asset_id, " ").strip()
                model = re.sub(rf"\b{re.escape(brand)}\b", " ", model, flags=re.IGNORECASE)
                model = re.sub(r"\s+", " ", model).strip(" +,-")
            desc_bits = [p for p in [kb_filled.get("typical_power_or_capacity"), f"RTO: {kb_filled.get('rto_office')}, {kb_filled.get('rto_state')}" if kb_filled.get("rto_state") else None] if p]
            payload_args: dict[str, object] = {
                "vehicleNumber": custom_asset_id,
                "categoryName": vcat,
                "typeName": vtype,
                "brandName": brand,
                "modelName": model[:60] if model else "",
                "fuelName": fuel,
                "supportsImplements": bool(kb_filled.get("supports_implements_hint") if kb_filled.get("supports_implements_hint") is not None else (vtype == "Tractor")),
            }
            if kb_filled.get("top_speed_hint") is not None:
                payload_args["topSpeed"] = kb_filled["top_speed_hint"]
            if kb_filled.get("ownership_type_hint"):
                payload_args["ownershipType"] = kb_filled["ownership_type_hint"]
            if desc_bits:
                payload_args["description"] = " | ".join(desc_bits)[:300]
            return _tool_resp("create_vehicle", payload_args, lang, started)
        return _clarification_resp(_VEHICLE_PROMPT, lang, started)

    return None


def try_resolve_inbuilt_writes(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    words: set[str],
    veh_plate: str | None,
    nums: list[float],
    date_args: dict[str, str],
    permitted: set[str],
    started: float,
    ctx_job_key: str | None = None,
) -> AiChatTurnResponse | None:
    """Zero-token deterministic parsers for User, Asset, Salary, Payment, Job, Maintenance, and Expense entries."""
    return (
        _try_user_entry(req, lang, words, permitted, started)
        or _try_asset_entry(req, lang, words, veh_plate, permitted, started)
        or _try_salary_entry(req, lang, words, nums, permitted, started)
        or _try_payment_entry(req, lang, words, nums, permitted, started)
        or try_job_update(req, lang, words, veh_plate, date_args, permitted, started, _tool_resp, ctx_job_key=ctx_job_key)
        or try_job_entry(
            req, lang, words, veh_plate, date_args, permitted, started,
            _WRITE_TRIGGERS, _READ_CONFLICTS, _tool_resp, _clarification_resp,
        )
        or try_maintenance_entry(
            req, lang, words, veh_plate, nums, date_args, permitted, started,
            _WRITE_TRIGGERS, _READ_CONFLICTS, _tool_resp, _clarification_resp,
        )
        or try_expense_update_or_delete(
            req, lang, words, veh_plate, nums, date_args, permitted, _tool_resp, started,
        )
        or _try_expense_entry(req, lang, words, veh_plate, nums, date_args, permitted, started)
    )
