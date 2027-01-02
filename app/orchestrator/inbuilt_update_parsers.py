import re
import time

from app.language.normalizer import LanguageAnalysis
from app.orchestrator.inbuilt_rate_card_parser import (
    _NON_UNIT_PHRASES_RE,
    _extract_implement_code,
    _extract_multi_rate_lines,
)
from app.orchestrator.local_learner import _extract_vehicle_plate
from app.schemas import (
    AiChatTurnRequest,
    AiChatTurnResponse,
    AiToolCall,
    AiUsageMetrics,
)

_EDIT_VERBS = {"update", "edit", "change", "modify", "rename", "set", "maathu", "maathunga"}
_EXCLUDED_TOPICS = {"job", "jobs", "expense", "expenses", "payment", "payments", "salary", "wage", "bata", "maintenance", "service"}

_USER_ROLES = (
    ("loader/unloader", "Loader/Unloader"),
    ("load and unload", "Loader/Unloader"),
    ("loading and unloading", "Loader/Unloader"),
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

_STATUS_VALUES = {
    "active": "Active",
    "available": "Available",
    "maintenance": "Maintenance",
    "inactive": "Inactive",
}
_OWNERSHIP_VALUES = {
    "own": "Own",
    "rental": "Rental",
    "lease": "Lease",
}


def _tool_resp(tool_name: str, args: dict[str, object], lang: LanguageAnalysis, started: float) -> AiChatTurnResponse:
    elapsed = max(1, int((time.perf_counter() - started) * 1000))
    return AiChatTurnResponse(
        status="tool_calls",
        reply="",
        detected_language=lang.detected_language,
        tool_calls=[AiToolCall(call_id="local_inbuilt_upd_1", tool_name=tool_name, arguments=args)],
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


def _grab_kv(text: str, key_pat: str, stop_pat: str) -> str | None:
    m = re.search(
        rf"\b(?:{key_pat})\s*[:=-]?\s*([^\n,;]+?)(?=\s+\b(?:{stop_pat})\b|[,;\n]|$)",
        text,
        re.IGNORECASE,
    )
    if not m:
        return None
    val = m.group(1).strip(" '\"")
    return val or None


def _try_update_vehicle(
    text: str, lang: LanguageAnalysis, words: set[str], veh_plate: str | None, permitted: set[str], started: float
) -> AiChatTurnResponse | None:
    if "update_vehicle" not in permitted:
        return None
    if not (words & {"vehicle", "vevhicel", "vevicel", "vehical", "tractor", "lorry", "truck", "tipper", "jcb", "harvester"}):
        return None
    if words & {"rate", "card", "meter", "odometer", "reading"} and not (words & {"model", "brand", "fuel", "status", "ownership", "notes", "year", "speed", "type"}):
        return None

    args: dict[str, object] = {}
    id_m = re.search(r"\bvehicleid\s+(\d+)\b", text, re.IGNORECASE)
    if id_m:
        args["vehicleId"] = int(id_m.group(1))
    elif veh_plate:
        args["vehicleNumber"] = veh_plate
        args["targetQuery"] = veh_plate

    stop = r"type|brand|model|fuel|km|hours?|meter|speed|year|ownership|status|notes?|desc|description|supports?|implements?"
    for field_key, pat in (
        ("typeName", r"vehicle\s*type|type"),
        ("brandName", r"brand"),
        ("modelName", r"model"),
        ("fuelName", r"fuel(?:\s*type)?"),
        ("description", r"notes?|description|desc"),
    ):
        val = _grab_kv(text, pat, stop)
        if val:
            args[field_key] = val

    st_m = re.search(r"\bstatus\s*[:=-]?\s*(active|available|maintenance|inactive)\b", text, re.IGNORECASE)
    if st_m:
        args["vehicleStatus"] = _STATUS_VALUES[st_m.group(1).lower()]
    ow_m = re.search(r"\bownership\s*[:=-]?\s*(own|rental|lease)\b", text, re.IGNORECASE)
    if ow_m:
        args["ownershipType"] = _OWNERSHIP_VALUES[ow_m.group(1).lower()]
    km_m = re.search(r"\b(?:km|kilometers?|meter|hours?)\s*[:=-]?\s*(\d+(?:\.\d+)?)\b", text, re.IGNORECASE)
    if km_m:
        v = float(km_m.group(1))
        args["currentKilometers"] = int(v) if v.is_integer() else v
    sp_m = re.search(r"\b(?:top\s*)?speed\s*[:=-]?\s*(\d+(?:\.\d+)?)\b", text, re.IGNORECASE)
    if sp_m:
        args["topSpeed"] = float(sp_m.group(1))
    yr_m = re.search(r"\b(?:mfg|manufacturing)?\s*year\s*[:=-]?\s*((?:19|20)\d{2})\b", text, re.IGNORECASE)
    if yr_m:
        args["manufacturingYear"] = int(yr_m.group(1))

    if any(k in args for k in ("vehicleId", "targetQuery")):
        return _tool_resp("update_vehicle", args, lang, started)
    return None


def _try_update_implement(
    text: str, lang: LanguageAnalysis, words: set[str], veh_plate: str | None, permitted: set[str], started: float
) -> AiChatTurnResponse | None:
    if "update_implement" not in permitted:
        return None
    if not (words & {"implement", "implements", "implementation", "equipment"}) and not _extract_implement_code(text, veh_plate):
        return None
    if words & {"rate", "card", "cards"}:
        return None

    args: dict[str, object] = {}
    id_m = re.search(r"\bimplementassetid\s+(\d+)\b", text, re.IGNORECASE)
    imp_code = _extract_implement_code(text, veh_plate)
    if id_m:
        args["implementAssetId"] = int(id_m.group(1))
    elif imp_code:
        args["implementCode"] = imp_code
        args["targetQuery"] = imp_code

    stop = r"name|category|master|ownership|status|notes?|desc|description"
    for field_key, pat in (
        ("implementName", r"name"),
        ("implementCategory", r"category|master"),
        ("description", r"notes?|description|desc"),
    ):
        val = _grab_kv(text, pat, stop)
        if val:
            args[field_key] = val

    st_m = re.search(r"\bstatus\s*[:=-]?\s*(active|available|maintenance|inactive)\b", text, re.IGNORECASE)
    if st_m:
        args["status"] = _STATUS_VALUES[st_m.group(1).lower()]
    ow_m = re.search(r"\bownership\s*[:=-]?\s*(own|rental|lease)\b", text, re.IGNORECASE)
    if ow_m:
        args["ownershipType"] = _OWNERSHIP_VALUES[ow_m.group(1).lower()]

    if not any(k in args for k in ("implementAssetId", "targetQuery")):
        name_m = re.search(
            r"\b(?:update|edit|change|modify|rename)\s+(?:the\s+)?(?:implement|implementation|equipment)\s+([A-Za-z0-9\- ]{2,40}?)(?=\s+\b(?:name|category|ownership|status|notes?|description|to)\b|[,;\n]|$)",
            text,
            re.IGNORECASE,
        )
        if name_m:
            args["targetQuery"] = name_m.group(1).strip()

    if any(k in args for k in ("implementAssetId", "targetQuery")):
        return _tool_resp("update_implement", args, lang, started)
    return None


def _try_update_rate_card(
    text: str, lang: LanguageAnalysis, words: set[str], veh_plate: str | None, permitted: set[str], started: float
) -> AiChatTurnResponse | None:
    if "update_rate_card" not in permitted:
        return None
    if not ("rate" in words and ("card" in words or "cards" in words or "ratecard" in words)):
        return None

    args: dict[str, object] = {}
    id_m = re.search(r"\bratecardid\s+(\d+)\b", text, re.IGNORECASE)
    imp_code = _extract_implement_code(text, veh_plate)
    if id_m:
        args["rateCardId"] = int(id_m.group(1))
    elif imp_code:
        args["targetQuery"] = imp_code
    elif veh_plate:
        args["targetQuery"] = veh_plate
    else:
        tq_m = re.search(
            r"\brate\s*cards?\s+['\"]?([A-Za-z0-9 ·—\-]{2,60}?)['\"]?(?=\s+\b(?:name|rate|waiting|status|customer|client|vehicle|implement|notes?|desc|description)\b|[,;\n]|$)",
            text,
            re.IGNORECASE,
        )
        if tq_m:
            args["targetQuery"] = tq_m.group(1).strip(" '\"")

    rate_lines, waiting_val, _ = _extract_multi_rate_lines(text, veh_plate)
    if rate_lines:
        args["unitType"] = rate_lines[0]["unitType"]
        args["ratePerUnit"] = rate_lines[0]["ratePerUnit"]
    if waiting_val is not None:
        args["waitingChargePerHour"] = waiting_val

    stop = r"rate|unit|waiting|status|customer|client|notes?|desc|description|vehicle|implement"
    rc_name = _grab_kv(text, r"name|rename", stop)
    if rc_name:
        args["rateCardName"] = rc_name
    cust = _grab_kv(text, r"customer|client", r"name|rate|unit|waiting|status|notes?|desc|description")
    if cust:
        args["customerName"] = cust
    desc = _grab_kv(text, r"notes?|description|desc", r"rate|unit|waiting|status|customer|client|name")
    if desc:
        args["description"] = desc

    st_m = re.search(r"\bstatus\s*[:=-]?\s*(active|inactive)\b", text, re.IGNORECASE)
    if st_m:
        args["isActive"] = st_m.group(1).title()

    if any(k in args for k in ("rateCardId", "targetQuery")):
        return _tool_resp("update_rate_card", args, lang, started)
    return None


def _try_update_user(
    text: str, lang: LanguageAnalysis, words: set[str], permitted: set[str], started: float
) -> AiChatTurnResponse | None:
    if "update_user" not in permitted:
        return None
    low = text.lower()
    matched_role_alias = next((alias for alias, _ in _USER_ROLES if re.search(rf"\b{re.escape(alias)}\b", low)), None)
    if not matched_role_alias and not (words & {"user", "member", "staff"}):
        return None

    args: dict[str, object] = {}
    id_m = re.search(r"\buserid\s+(\d+)\b", text, re.IGNORECASE)
    if id_m:
        args["userId"] = int(id_m.group(1))
    else:
        tq_m = re.search(
            r"\b(?:update|edit|change|modify)\s+(?:the\s+)?(?:user|member|staff|customer|client|driver|loader|unloader|operator|helper|conductor|owner)\s+([A-Za-z][A-Za-z .]{1,40}?)(?=\s+\b(?:name|role|phone|mobile|alt|alternate|email|mail|address|status|licen[cs]e|expiry|experience|spec|specialization)\b|[,;\n]|$)",
            text,
            re.IGNORECASE,
        )
        if tq_m:
            args["targetQuery"] = tq_m.group(1).strip()

    stop = r"name|role|phone|mobile|alt|alternate|email|mail|address|status|licen[cs]e|expiry|experience|spec|specialization"
    name_val = _grab_kv(text, r"name", stop)
    if name_val:
        args["name"] = name_val
    role_val = _grab_kv(text, r"role", stop)
    if role_val:
        canonical = next((canon for alias, canon in _USER_ROLES if alias in role_val.lower()), role_val)
        args["roleName"] = canonical
    phone_m = re.search(r"\b(?:phone|mobile|mob|ph)\s*[:=-]?\s*(\+?91[\s-]?)?([6-9]\d{4}[\s-]?\d{5}|[6-9]\d{9})\b", text, re.IGNORECASE)
    if phone_m:
        args["phoneNo"] = re.sub(r"\D", "", phone_m.group(2))
    alt_m = re.search(r"\b(?:alt|alternate)(?:\s*(?:phone|mobile|no))?\s*[:=-]?\s*(\+?91[\s-]?)?([6-9]\d{4}[\s-]?\d{5}|[6-9]\d{9})\b", text, re.IGNORECASE)
    if alt_m:
        args["alternatePhoneNo"] = re.sub(r"\D", "", alt_m.group(2))
    email_m = re.search(r"\b([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b", text)
    if email_m:
        args["email"] = email_m.group(1)
    addr = _grab_kv(text, r"address", stop)
    if addr:
        args["address"] = addr
    lic = _grab_kv(text, r"licen[cs]e(?:\s*(?:no|number))?", stop)
    if lic:
        args["licenseNo"] = lic.upper()
    exp_m = re.search(r"\bexpiry(?:\s*date)?\s*[:=-]?\s*(20\d{2}-\d{2}-\d{2})\b", text, re.IGNORECASE)
    if exp_m:
        args["licenseExpiryDate"] = exp_m.group(1)
    yrs_m = re.search(r"\bexperience(?:\s*years?)?\s*[:=-]?\s*(\d{1,2})\b", text, re.IGNORECASE)
    if yrs_m:
        args["experienceYears"] = int(yrs_m.group(1))
    spec = _grab_kv(text, r"specialization|spec", stop)
    if spec:
        args["specialization"] = spec
    st_m = re.search(r"\bstatus\s*[:=-]?\s*(active|inactive)\b", text, re.IGNORECASE)
    if st_m:
        args["isActive"] = st_m.group(1).title()

    if any(k in args for k in ("userId", "targetQuery")):
        return _tool_resp("update_user", args, lang, started)
    return None


def try_resolve_entity_updates(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    words: set[str],
    permitted: set[str],
    started: float,
) -> AiChatTurnResponse | None:
    """Zero-token deterministic parsers for editing existing Vehicles, Implements, Rate Cards, and Users."""
    if not (words & _EDIT_VERBS):
        return None
    text = req.message or ""
    # Allow "status Maintenance" on Vehicle/Implement edits without treating it as a maintenance record
    topic_scan = re.sub(r"\bstatus\s*[:=-]?\s*maintenance\b", " ", text, flags=re.IGNORECASE)
    topic_words = set(re.findall(r"[a-z0-9_]+", topic_scan.lower()))
    if topic_words & _EXCLUDED_TOPICS:
        return None
    if "?" in text and not (words & {"update", "edit", "change", "modify", "rename"}):
        return None
    veh_plate = _extract_vehicle_plate(_NON_UNIT_PHRASES_RE.sub(" ", text))
    return (
        _try_update_rate_card(text, lang, words, veh_plate, permitted, started)
        or _try_update_implement(text, lang, words, veh_plate, permitted, started)
        or _try_update_user(text, lang, words, permitted, started)
        or _try_update_vehicle(text, lang, words, veh_plate, permitted, started)
    )
