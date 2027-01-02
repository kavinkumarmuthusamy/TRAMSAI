from datetime import date, timedelta
import json
import re
import time

from app.language.fuzzy_corrector import (
    correct_fleet_text,
    correct_words,
    is_fuzzy_domain_noise_word,
)
from app.language.normalizer import LanguageAnalysis
from app.orchestrator.inbuilt_calculator import try_resolve_calculation_query
from app.orchestrator.inbuilt_gap_queries import try_resolve_gap_or_filter_query
from app.orchestrator.inbuilt_rate_card_parser import try_resolve_rate_card_entry
from app.orchestrator.inbuilt_reports import try_resolve_unified_report_query
from app.orchestrator.inbuilt_update_parsers import try_resolve_entity_updates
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


_MONTH_NAMES = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


_KNOWN_BRAND_TOKENS: dict[str, str] = {
    "swaraj": "Swaraj",
    "mahindra": "Mahindra",
    "kubota": "Kubota",
    "sonalika": "Sonalika",
    "eicher": "Eicher",
    "tata": "Tata",
    "leyland": "Ashok Leyland",
    "ashok": "Ashok Leyland",
    "deere": "John Deere",
    "maruti": "Maruti",
    "suzuki": "Suzuki",
    "hyundai": "Hyundai",
    "bharatbenz": "BharatBenz",
    "escorts": "Escorts",
    "farmtrac": "Farmtrac",
    "powertrac": "Powertrac",
    "massey": "Massey Ferguson",
    "ferguson": "Massey Ferguson",
    "tafe": "TAFE",
    "yanmar": "Yanmar",
    "holland": "New Holland",
    "vst": "VST",
    "captain": "Captain",
    "solis": "Solis",
    "indofarm": "Indo Farm",
    "preet": "Preet",
    "kartar": "Kartar",
    "jcb": "JCB",
    "hitachi": "Hitachi",
    "komatsu": "Komatsu",
    "sany": "Sany",
    "volvo": "Volvo",
    "case": "Case",
    "hyva": "Hyva",
    "shaktiman": "Shaktiman",
    "fieldking": "Fieldking",
    "maschio": "Maschio",
    "lemken": "Lemken",
    "landforce": "Landforce",
    "dasmesh": "Dasmesh",
    "bajaj": "Bajaj",
    "force": "Force",
}

_GENERIC_VEH_TYPES = {"tractor", "tractors", "lorry", "truck", "tipper", "jcb", "backhoe", "harvester", "trailer"}


_NON_ENTITY_STOPWORDS = {
    "hi", "hello", "hey", "bye", "thanks", "thank", "ok", "okay", "yes", "no", "yeah", "nope",
    "please", "pls", "sorry", "help", "guide", "explain", "how", "what", "why", "when", "where",
    "who", "which", "compare", "vs", "good", "morning", "afternoon", "evening", "night",
    "cancel", "confirm", "reset", "clear", "stop", "start", "open", "close", "test", "ping",
    "debug", "check", "tell", "show", "list", "give", "find", "search", "summary", "overview",
    "total", "status", "report", "reports", "seri", "sari", "aama", "venam", "illa", "enna",
    "epdi", "evlo", "unknown", "nothing", "anything", "something", "everything", "time", "date",
    "today", "yesterday", "tomorrow", "month", "week", "year", "weather", "rain", "distance",
    "pincode", "holiday", "holidays",
}


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", (text or "").lower()))


def _last_day_of_month(year: int, month: int) -> int:
    if month == 2:
        is_leap = (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)
        return 29 if is_leap else 28
    return 30 if month in {4, 6, 9, 11} else 31


def _indian_fy_quarter_bounds(year: int, q: int) -> dict[str, str]:
    """Indian Financial Year quarters: Q1=Apr-Jun, Q2=Jul-Sep, Q3=Oct-Dec, Q4=Jan-Mar."""
    if q == 1:
        return {"fromDate": f"{year}-04-01", "toDate": f"{year}-06-30"}
    if q == 2:
        return {"fromDate": f"{year}-07-01", "toDate": f"{year}-09-30"}
    if q == 3:
        return {"fromDate": f"{year}-10-01", "toDate": f"{year}-12-31"}
    return {"fromDate": f"{year}-01-01", "toDate": f"{year}-03-31"}


def _resolve_date_range(lang: LanguageAnalysis, reference_date: str, words: set[str], raw_text: str = "") -> dict[str, str]:
    raw = raw_text or ""
    low = raw.lower()

    # 1. Explicit ISO dates (YYYY-MM-DD)
    iso_dates = re.findall(r"\b(20\d{2}-\d{2}-\d{2})\b", raw)
    if len(iso_dates) >= 2:
        d1, d2 = sorted(iso_dates[:2])
        return {"fromDate": d1, "toDate": d2}
    if len(iso_dates) == 1:
        return {"fromDate": iso_dates[0], "toDate": iso_dates[0]}

    # 2. Indian DD/MM/YYYY or DD-MM-YYYY dates
    dmy_found: list[str] = []
    for m in re.finditer(r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b", raw):
        d_i, m_i, y_i = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= m_i <= 12 and 1 <= d_i <= _last_day_of_month(y_i, m_i):
            dmy_found.append(f"{y_i:04d}-{m_i:02d}-{d_i:02d}")
    if len(dmy_found) >= 2:
        d1, d2 = sorted(dmy_found[:2])
        return {"fromDate": d1, "toDate": d2}
    if len(dmy_found) == 1:
        return {"fromDate": dmy_found[0], "toDate": dmy_found[0]}

    # 3. Relative single-day tokens from language normalizer
    rel = {
        entry.split("=", 1)[0].strip().lower(): entry.split("=", 1)[1].strip()
        for entry in lang.resolved_dates
        if "=" in entry
    }
    target = rel.get("day_before_yesterday") or rel.get("yesterday") or rel.get("today")
    if target:
        return {"fromDate": target, "toDate": target}

    try:
        ref = date.fromisoformat(reference_date)
    except ValueError:
        return {}

    # 4. Rolling ranges: "last 7 days", "past 30 days", "last 3 months"
    m_days = re.search(r"\b(?:last|past)\s+(\d{1,3})\s*(?:days?|naal)\b", low)
    if m_days:
        n_days = max(1, min(366, int(m_days.group(1))))
        return {"fromDate": (ref - timedelta(days=n_days - 1)).isoformat(), "toDate": ref.isoformat()}
    m_months = re.search(r"\b(?:last|past)\s+(\d{1,2})\s*(?:months?|maasam|masam)\b", low)
    if m_months:
        n_mo = max(1, min(24, int(m_months.group(1))))
        y, mo = ref.year, ref.month - (n_mo - 1)
        while mo <= 0:
            mo += 12
            y -= 1
        return {"fromDate": f"{y:04d}-{mo:02d}-01", "toDate": ref.isoformat()}

    # 5. Day + month name pairs: "from 1 dec to 15 dec", "15 dec 2026", "dec 15"
    month_pat = "|".join(sorted(_MONTH_NAMES.keys(), key=len, reverse=True))
    dm_pairs: list[str] = []
    for m in re.finditer(rf"\b(\d{{1,2}})\s+({month_pat})(?:\s+(20\d{{2}}))?\b", low):
        d_i, m_i, y_i = int(m.group(1)), _MONTH_NAMES[m.group(2)], int(m.group(3)) if m.group(3) else ref.year
        if 1 <= d_i <= _last_day_of_month(y_i, m_i):
            dm_pairs.append(f"{y_i:04d}-{m_i:02d}-{d_i:02d}")
    if not dm_pairs:
        for m in re.finditer(rf"\b({month_pat})\s+(\d{{1,2}})(?:,?\s*(20\d{{2}}))?\b", low):
            m_i, d_i, y_i = _MONTH_NAMES[m.group(1)], int(m.group(2)), int(m.group(3)) if m.group(3) else ref.year
            if 1 <= d_i <= _last_day_of_month(y_i, m_i):
                dm_pairs.append(f"{y_i:04d}-{m_i:02d}-{d_i:02d}")
    if len(dm_pairs) >= 2:
        d1, d2 = sorted(dm_pairs[:2])
        return {"fromDate": d1, "toDate": d2}
    if len(dm_pairs) == 1:
        return {"fromDate": dm_pairs[0], "toDate": dm_pairs[0]}

    # 6. Named whole month: "dec 2026", "november"
    m_num = next((m for k, m in _MONTH_NAMES.items() if k in words), None)
    if m_num is not None:
        yr_m = re.search(r"\b(20\d{2})\b", raw)
        yr = int(yr_m.group(1)) if yr_m else ref.year
        last_day = _last_day_of_month(yr, m_num)
        return {"fromDate": f"{yr}-{m_num:02d}-01", "toDate": f"{yr}-{m_num:02d}-{last_day:02d}"}

    is_prev = bool(words & {"last", "previous", "prev", "pona", "earlier", "past"})

    # 7. Quarter / Financial Year / Calendar Year / Annual
    q_m = re.search(r"\bq([1-4])\b", low)
    if q_m:
        yr_m = re.search(r"\b(20\d{2})\b", raw)
        yr = int(yr_m.group(1)) if yr_m else ref.year
        return _indian_fy_quarter_bounds(yr, int(q_m.group(1)))
    if "quarter" in words:
        cur_q = 4 if ref.month <= 3 else ((ref.month - 4) // 3) + 1
        q_target = (cur_q - 1 if cur_q > 1 else 4) if is_prev else cur_q
        yr_target = ref.year - 1 if (is_prev and q_target == 3 and cur_q == 4) else (ref.year - 1 if (is_prev and cur_q == 1) else ref.year)
        return _indian_fy_quarter_bounds(yr_target, q_target)
    if words & {"fy", "financial"} and "year" in words or "fy" in words:
        fy_start_yr = ref.year if ref.month >= 4 else ref.year - 1
        if is_prev:
            fy_start_yr -= 1
        return {"fromDate": f"{fy_start_yr}-04-01", "toDate": f"{fy_start_yr + 1}-03-31"}
    if words & {"year", "annual", "yearly"}:
        yr = ref.year - 1 if is_prev else ref.year
        return {"fromDate": f"{yr}-01-01", "toDate": f"{yr}-12-31"}

    if words & {"week", "vaaram"}:
        if is_prev:
            return {"fromDate": (ref - timedelta(days=13)).isoformat(), "toDate": (ref - timedelta(days=7)).isoformat()}
        return {"fromDate": (ref - timedelta(days=6)).isoformat(), "toDate": ref.isoformat()}
    if words & {"month", "maasam", "masam"}:
        if is_prev:
            prev_end = ref.replace(day=1) - timedelta(days=1)
            prev_start = prev_end.replace(day=1)
            return {"fromDate": prev_start.isoformat(), "toDate": prev_end.isoformat()}
        return {"fromDate": ref.replace(day=1).isoformat(), "toDate": ref.isoformat()}
    return {}


def _resolve_context_vehicle_or_job(req: AiChatTurnRequest, words: set[str], raw_text: str) -> tuple[str | None, str | None]:
    """Resolves explicit or recent-context vehicle plate / job key for pronouns like 'this vehicle' / 'same job'."""
    veh_plate = _extract_vehicle_plate(raw_text)
    job_m = re.search(r"\b(JOB-\d+)\b", raw_text or "", re.IGNORECASE)
    job_key = job_m.group(1).upper() if job_m else None

    has_ref = bool(
        (words & {"same", "it", "its", "above"})
        or re.search(r"\b(?:this|that|indha|andha|same|above)\s+(?:vehicle|vevhicel|vevicel|vandi|tractor|lorry|truck|jcb|harvester|job)\b", (raw_text or "").lower())
    )
    if not has_ref:
        return veh_plate, job_key

    for msg in reversed(req.history[-6:]):
        if veh_plate is None:
            plates = re.findall(
                r"\b(?!(?:rs|in|to|on|of|at|by|no|pm|am)\b)([A-Z]{2}(?:\s*-?\s*\d{1,2}\s*[A-Z]{1,3}\s*-?\s*\d{1,4}|-?\d{4,6}))\b",
                msg.content or "",
                re.IGNORECASE,
            )
            norm_plates = list(dict.fromkeys(re.sub(r"[\s-]+", "", p).upper() for p in plates))
            if len(norm_plates) == 1:
                veh_plate = norm_plates[0]
        if job_key is None:
            jobs = list(dict.fromkeys(j.upper() for j in re.findall(r"\b(JOB-\d+)\b", msg.content or "", re.IGNORECASE)))
            if len(jobs) == 1:
                job_key = jobs[0]
        if veh_plate and job_key:
            break

    return veh_plate, job_key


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


def _try_resolve_attached_media_action(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    citations: list[AiRagCitation],
    words: set[str],
    permitted: set[str],
    started: float,
) -> AiChatTurnResponse | None:
    """Zero-token handling when user attaches an analyzed meter/bill/DL photo in chat and asks to save or summarize it."""
    if not req.media_context or req.media_context.injection_detected:
        return None
    raw_summary = (req.media_context.extracted_summary or "").strip()
    if not raw_summary.startswith("{"):
        return None
    try:
        parsed = json.loads(raw_summary)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None

    mtype = str(parsed.get("MeterType") or parsed.get("DetectedAssetKind") or "").lower()
    want_save = bool(words & {"add", "create", "save", "insert", "podu", "pannu", "update", "log", "record", "entry"})
    want_maint = bool(words & {"maintenance", "maintance", "service"})

    if want_save and mtype == "vehicle" and "create_vehicle" in permitted:
        v_args: dict[str, object] = {
            "vehicleNumber": parsed.get("MatchedVehicleNumber") or parsed.get("VehicleHint") or "",
            "categoryName": parsed.get("VehicleCategoryHint") or "Tractor",
            "typeName": parsed.get("VehicleTypeHint") or "Tractor",
            "brandName": parsed.get("BrandHint") or "",
            "modelName": parsed.get("ModelHint") or "",
            "fuelName": parsed.get("FuelTypeHint") or "Diesel",
            "ownershipType": parsed.get("OwnershipTypeHint") or "Own",
            "description": parsed.get("AssetDescriptionHint") or "",
        }
        if parsed.get("ReadingValue") is not None:
            v_args["currentKilometers"] = parsed["ReadingValue"]
        if parsed.get("TopSpeedHint") is not None:
            v_args["topSpeed"] = parsed["TopSpeedHint"]
        if parsed.get("SupportsImplementsHint") is not None:
            v_args["supportsImplements"] = bool(parsed["SupportsImplementsHint"])
        use_orig = bool(words & {"original", "raw", "orginal"})
        chosen_mid = parsed.get("PrimaryMediaAssetId") if use_orig else (parsed.get("StudioMediaAssetId") or req.media_context.media_asset_id)
        if chosen_mid:
            v_args["imageMediaAssetId"] = chosen_mid
        return _ok_tool("create_vehicle", v_args, lang, citations, started)

    if want_save and mtype == "implement" and "create_implement" in permitted:
        i_args: dict[str, object] = {
            "implementCategory": parsed.get("ImplementCategoryHint") or "Rotavator",
            "implementName": parsed.get("ImplementNameHint") or parsed.get("DocumentTitle") or "Implement Asset",
            "compatibleVehicleType": parsed.get("VehicleTypeHint") or "Tractor",
            "ownershipType": parsed.get("OwnershipTypeHint") or "Own",
            "description": parsed.get("AssetDescriptionHint") or "",
        }
        use_orig = bool(words & {"original", "raw", "orginal"})
        chosen_mid = parsed.get("PrimaryMediaAssetId") if use_orig else (parsed.get("StudioMediaAssetId") or req.media_context.media_asset_id)
        if chosen_mid:
            i_args["imageMediaAssetId"] = chosen_mid
        return _ok_tool("create_implement", i_args, lang, citations, started)

    if want_save and mtype == "expense_bill" and parsed.get("BillAmount") and "create_expense" in permitted:
        args: dict[str, object] = {
            "title": parsed.get("DocumentTitle") or f"{parsed.get('CategoryHint') or 'Bill'} Expense",
            "amount": parsed.get("BillAmount"),
            "expenseDate": parsed.get("BillDate") or req.reference_date,
            "paymentMode": parsed.get("PaymentMode") or "Cash",
            "categoryName": parsed.get("CategoryHint") or "General",
        }
        if parsed.get("MatchedVehicleNumber"):
            args["vehicleNumber"] = parsed["MatchedVehicleNumber"]
        if parsed.get("VendorName"):
            args["vendorName"] = parsed["VendorName"]
        if parsed.get("BillNumber"):
            args["billNumber"] = parsed["BillNumber"]
        return _ok_tool("create_expense", args, lang, citations, started)

    if want_save and parsed.get("ReadingValue") is not None:
        if want_maint and "create_maintenance_reading" in permitted and parsed.get("MatchedVehicleNumber"):
            m_args: dict[str, object] = {
                "vehicleNumber": parsed["MatchedVehicleNumber"],
                "maintenanceTypeName": parsed.get("MaintenanceTypeHint") or "Service",
                "serviceDate": parsed.get("BillDate") or req.reference_date,
                "serviceReading": parsed["ReadingValue"],
            }
            if parsed.get("NextServiceReading") is not None:
                m_args["nextServiceReading"] = parsed["NextServiceReading"]
            return _ok_tool("create_maintenance_reading", m_args, lang, citations, started)
        if "update_vehicle_meter_reading" in permitted and parsed.get("MatchedVehicleNumber"):
            return _ok_tool(
                "update_vehicle_meter_reading",
                {"vehicleNumber": parsed["MatchedVehicleNumber"], "readingValue": parsed["ReadingValue"]},
                lang, citations, started,
            )

    if not want_save and bool(words & {"what", "show", "read", "extract", "summary", "details", "check", "enna"}):
        bits = [f"- **Detected Kind:** {mtype or 'photo'}"]
        if parsed.get("VehicleCategoryHint") or parsed.get("VehicleTypeHint"):
            bits.append(f"- **Category / Type:** {parsed.get('VehicleCategoryHint') or '-'} / {parsed.get('VehicleTypeHint') or '-'}")
        if parsed.get("BrandHint") or parsed.get("ModelHint"):
            bits.append(f"- **Brand / Model:** {parsed.get('BrandHint') or '-'} {parsed.get('ModelHint') or ''}".strip())
        if parsed.get("FuelTypeHint"):
            bits.append(f"- **Confirmed Fuel:** {parsed['FuelTypeHint']}")
        if parsed.get("RtoOffice") or parsed.get("RtoState"):
            bits.append(f"- **RTO Region:** {', '.join(p for p in (parsed.get('RtoOffice'), parsed.get('RtoState')) if p)}")
        if parsed.get("MatchedVehicleNumber") or parsed.get("VehicleHint"):
            bits.append(f"- **Vehicle:** {parsed.get('MatchedVehicleNumber') or parsed.get('VehicleHint')}")
        if parsed.get("ImplementCategoryHint") or parsed.get("ImplementNameHint"):
            bits.append(f"- **Implement:** {parsed.get('ImplementNameHint') or '-'} ({parsed.get('ImplementCategoryHint') or '-'})")
        if parsed.get("ReadingValue") is not None:
            bits.append(f"- **Reading:** {parsed['ReadingValue']} {parsed.get('Unit') or ''}".strip())
        if parsed.get("BillAmount") is not None:
            bits.append(f"- **Bill Amount:** ₹{float(parsed['BillAmount']):,.2f} ({parsed.get('PaymentMode') or 'Cash'})")
        if parsed.get("VendorName"):
            bits.append(f"- **Vendor:** {parsed['VendorName']}")
        if parsed.get("DriverName") or parsed.get("LicenseNo"):
            bits.append(f"- **Driver:** {parsed.get('DriverName') or '-'} | **DL:** {parsed.get('LicenseNo') or '-'}")
        if parsed.get("MissingFields"):
            bits.append(f"- **Missing Fields:** {', '.join(str(x) for x in parsed['MissingFields'])}")
        elapsed = max(1, int((time.perf_counter() - started) * 1000))
        return AiChatTurnResponse(
            status="final_answer",
            reply="**Extracted Photo Summary:**\n" + "\n".join(bits) + "\n\nSay **'save vehicle'**, **'save implement'**, **'save expense'**, or **'save meter reading'** to confirm.",
            detected_language=lang.detected_language,
            citations=citations,
            usage=AiUsageMetrics(
                provider_key="local-inbuilt",
                model_name="trams-inbuilt-ocr",
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                estimated_cost_usd=0.0,
                latency_ms=elapsed,
            ),
        )
    return None


def try_resolve_inbuilt(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    citations: list[AiRagCitation],
) -> AiChatTurnResponse | None:
    """Zero-token built-in deterministic intent + RAG router safe for Render hosting (no Ollama needed)."""
    if req.tool_round_outputs or not req.permitted_tools:
        return None

    pref = (req.preferred_provider or "").strip().lower()
    if pref not in {"", "auto", "local", "local-inbuilt"}:
        return None

    started = time.perf_counter()
    permitted = {t.name for t in req.permitted_tools}
    corrected_msg = correct_fleet_text(req.message)
    words = correct_words(_word_set(f"{lang.normalized_english_hint} {corrected_msg} {req.message}"))
    if req.media_context:
        return _try_resolve_attached_media_action(req, lang, citations, words, permitted, started)
    veh_plate, ctx_job_key = _resolve_context_vehicle_or_job(req, words, req.message)
    nums = _extract_non_vehicle_numbers(req.message)
    date_args = _resolve_date_range(lang, req.reference_date, words, req.message)

    def _clean_lookup_q(*extra_stop: str) -> str | None:
        base_stop = (
            "list|show|view|get|search|find|display|check|give|that|this|the|for|of|in|on|with|"
            "any|details?|info|history|records?|record|status|have|has|is|are|all|please|pls|"
            "how|many|much|count|total|number|numbers|me|my|our|by|from|name|names|"
            "irukka|iruku|enna|sollu|sollunga|kaattu|kaattunga|kudu|paaru|ethana"
        )
        all_stop = base_stop + ("|" + "|".join(re.escape(s) for s in extra_stop) if extra_stop else "")
        c = re.sub(rf"\b(?:{all_stop})\b", " ", corrected_msg or req.message or "", flags=re.IGNORECASE)
        c = re.sub(r"[—–\-:,()?]+", " ", c)
        kept = [tok for tok in c.split() if not is_fuzzy_domain_noise_word(tok)]
        res = re.sub(r"\s+", " ", " ".join(kept)).strip()
        return res if len(res) >= 2 else None

    # -1. Zero-token capabilities / help guide & Tanglish/Hindi greetings (keeps hi/hello/thanks/ok returning None)
    low_trim = (req.message or "").strip().lower().rstrip("!?., ")
    if low_trim in {
        "help", "commands", "command", "menu", "capabilities", "features",
        "what can you do", "what do you do", "epdi use pannanum", "vanakkam", "namaste",
    }:
        elapsed = max(1, int((time.perf_counter() - started) * 1000))
        help_reply = (
            "**TRAMS AI — Zero-Token Fleet & Farm Assistant**\n"
            "- **Fleet & Masters:** `list of vehicles`, `Swaraj 855`, `implements`, `brands`, `drivers`, `clients`, `rate cards`\n"
            "- **Expenses & Income:** `TN56 diesel 2500 upi`, `last 30 days diesel expense`, `expense summary this quarter`\n"
            "- **Jobs & Payments:** `create job`, `extend this job 2 days`, `who owes me money`, `pending payments`, `record payment 5000 cash`\n"
            "- **Maintenance & Salary:** `TN56 oil change 14900`, `maintenance due`, `calculate salary`, `monthly 18000 3 daily days at 700`\n"
            "- **Math, GST & Units:** `1200 * 4 + 300`, `5000 + 18% gst`, `3 acres to cents`, `fuel needed for 300 km at 6 kmpl`\n"
            "- **Reports & Bulk Import:** `joined report client wise`, `last financial year profit report`, or upload Excel/CSV/Text/PDF via the spreadsheet icon\n"
            "- **Smart Photo & Open Data:** Upload vehicle/implement/bill/meter photos, or ask weather, pincode, distance & holidays."
        )
        return AiChatTurnResponse(
            status="final_answer",
            reply=help_reply,
            detected_language=lang.detected_language,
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

    # 0a. All-column entity updates (Vehicle, Implement, Rate Card, Customer/Driver/Staff) before create flows
    upd_res = try_resolve_entity_updates(req, lang, words, permitted, started)
    if upd_res is not None:
        return upd_res

    # 0b. Rate Card creation (4 scopes, multi-line rates, inline numbered answers, or multi-turn) before _WRITE_EXCLUDES
    rate_card_res = try_resolve_rate_card_entry(req, lang, citations, words, permitted, started, ctx_veh_plate=veh_plate)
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
    inbuilt_write_res = try_resolve_inbuilt_writes(
        req, lang, words, veh_plate, nums, date_args, permitted, started, ctx_job_key=ctx_job_key,
    )
    if inbuilt_write_res is not None:
        return inbuilt_write_res

    # 2b. Maintenance, Expense, Salary, GST, Unit Conversions, Arithmetic & Profit Calculations
    calc_res = try_resolve_calculation_query(req, lang, citations, words, veh_plate, nums, date_args, permitted, started)
    if calc_res is not None:
        return calc_res

    # All remaining built-in intents are READ-ONLY queries; abort if write/comparison intent present
    # Allow brand name "New Holland" without treating "new" as a write verb,
    # and allow read queries like "job cancel list" / "cancelled jobs" without treating "cancel" as a delete command.
    effective_write_excludes = _WRITE_EXCLUDES - ({"new"} if "new holland" in (corrected_msg or "").lower() else set())
    if words & {"list", "show", "get", "give", "all", "report", "count", "view", "find", "cancelled", "canceled", "cancled"}:
        effective_write_excludes = effective_write_excludes - {"cancel"}
    if words & effective_write_excludes:
        return None

    # 2c. Cross-table gap/missing-mapping audits, rate-unit filters, cancelled jobs & client unpaid jobs
    gap_res = try_resolve_gap_or_filter_query(
        req, lang, citations, words, veh_plate, date_args, permitted, started, corrected_msg=corrected_msg,
    )
    if gap_res is not None:
        return gap_res

    # 3. Cross-table joined report across all TRAMS tables with arbitrary filters & grouping
    unified_rep = try_resolve_unified_report_query(
        req, lang, citations, words, veh_plate, date_args, permitted, started, corrected_msg=corrected_msg,
    )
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
    has_unpaid_cue = bool(words & {"unpaid", "due", "outstanding", "bakki", "balance"} or ("not" in words and "paid" in words))
    if matched_role and not (words & role_collision_words) and not (matched_role == "Client" and has_unpaid_cue and "role" not in words and "user" not in words) and (
        words & {"role", "roles", "user", "users", "list", "show", "all", "members", "staff", "get", "check", "find"}
        or matched_role in {"Owner", "Loader", "Operator", "Helper", "Conductor", "Developer"}
    ):
        if matched_role == "Driver" and "search_drivers" in permitted and "role" not in words and "user" not in words:
            drv_q = _clean_lookup_q("driver", "drivers", "license", "licence", "expiring", "expiry", "date", "dates")
            return _ok_tool("search_drivers", {"query": drv_q} if drv_q else {}, lang, citations, started)
        if matched_role == "Client" and "role" not in words and "user" not in words:
            c_q = _clean_lookup_q("client", "clients", "customer", "customers", "profile", "statement", "against", "particular", "specific")
            if c_q and "get_client_details" in permitted:
                return _ok_tool("get_client_details", {"customerName": c_q}, lang, citations, started)
            if "search_customers" in permitted:
                return _ok_tool("search_customers", {"query": c_q} if c_q else {}, lang, citations, started)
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
    if (words & {"rate", "rates"}) and (
        (words & {"card", "cards"})
        or (veh_plate and not nums and not (words & {"diesel", "petrol", "fuel", "expense", "expenses", "job", "jobs", "salary", "wage", "oil"}))
    ) and "search_rate_cards" in permitted:
        rc_args: dict[str, object] = {}
        if veh_plate:
            rc_args["vehicleNumber"] = veh_plate
            rc_args["query"] = veh_plate
        else:
            cleaned_rc_q = re.sub(
                r"\b(?:rate|rates|cards?|list|show|view|get|search|find|display|check|give|that|this|the|for|of|in|on|with|"
                r"vehicle|vehicles|vevhicel|vevicel|vehicel|vechicle|vahicle|vandi|matched|match|any|details?|have|has|is|are|"
                r"or|not|available|existing|irukka|iruku|enna|sollu|sollunga|kaattu|kaattunga|kudu|paaru|all|please|pls|"
                r"client|customer)\b",
                " ",
                corrected_msg or req.message or "",
                flags=re.IGNORECASE,
            )
            cleaned_rc_q = re.sub(r"[—–\-:,()?]+", " ", cleaned_rc_q)
            cleaned_rc_q = re.sub(r"\s+", " ", cleaned_rc_q).strip()
            if len(cleaned_rc_q) >= 2:
                rc_args["query"] = cleaned_rc_q
        return _ok_tool("search_rate_cards", rc_args, lang, citations, started)

    if words & {"waiting"} and words & {"charge", "charges"} and "search_waiting_charges" in permitted:
        w_args: dict[str, object] = {}
        w_q = ctx_job_key or _clean_lookup_q("waiting", "charge", "charges")
        if w_q:
            w_args["query"] = w_q
        return _ok_tool("search_waiting_charges", w_args, lang, citations, started)
    if words & {"salary"} and words & {"config", "configs", "rule", "rules"} and "search_salary_configs" in permitted:
        sc_q = _clean_lookup_q("salary", "config", "configs", "rule", "rules", "wage", "wages")
        return _ok_tool("search_salary_configs", {"query": sc_q} if sc_q else {}, lang, citations, started)
    if (words & {"tally", "tallies", "payout", "payouts"}) and not (words & {"unsettled", "pending"}) and "search_payroll_tallies" in permitted:
        pt_args: dict[str, object] = dict(date_args)
        pt_q = _clean_lookup_q("tally", "tallies", "payout", "payouts", "payroll", "salary", "wage", "wages", "today", "yesterday", "month", "week")
        if pt_q:
            pt_args["query"] = pt_q
        return _ok_tool("search_payroll_tallies", pt_args, lang, citations, started)
    if words & {"bank"} and words & {"account", "accounts"} and "search_bank_accounts" in permitted:
        b_q = _clean_lookup_q("bank", "account", "accounts")
        return _ok_tool("search_bank_accounts", {"query": b_q} if b_q else {}, lang, citations, started)
    if words & {"expense", "expenses"} and words & {"category", "categories"} and "search_expense_categories" in permitted:
        ec_q = _clean_lookup_q("expense", "expenses", "category", "categories")
        return _ok_tool("search_expense_categories", {"query": ec_q} if ec_q else {}, lang, citations, started)
    if words & {"maintenance", "maintance", "maintainance", "service"} and words & {"type", "types"} and "search_maintenance_types" in permitted:
        mt_q = _clean_lookup_q("maintenance", "maintance", "maintainance", "service", "type", "types")
        return _ok_tool("search_maintenance_types", {"query": mt_q} if mt_q else {}, lang, citations, started)
    if "search_vehicle_masters" in permitted:
        if words & {"category", "categories"} and not (words & {"implement", "implements", "expense", "expenses", "driver", "client", "customer", "job", "salary", "payment", "maintenance"}):
            if words & {"vehicle", "vehicles", "list", "show", "all", "get", "view", "display", "what", "which"} or len(words) <= 3:
                return _ok_tool("search_vehicle_masters", {"masterType": "categories"}, lang, citations, started)
        if words & {"brand", "brands"} and not (words & {"implement", "implements", "expense", "expenses", "driver", "client", "customer", "job", "salary", "payment", "maintenance"}):
            br_q = _clean_lookup_q("brand", "brands", "vehicle", "vehicles", "list", "show", "all", "get", "view", "display", "what", "which", "available")
            if veh_plate or br_q or words & {"vehicle", "vehicles", "list", "show", "all", "get", "view", "display", "what", "which", "available"} or len(words) <= 3:
                return _ok_tool("search_vehicle_masters", {"masterType": "brands", **({"query": br_q} if br_q else {})}, lang, citations, started)
        if words & {"fuel"} and words & {"type", "types"}:
            return _ok_tool("search_vehicle_masters", {"masterType": "fuel_types"}, lang, citations, started)
        if words & {"vehicle", "vehicles"} and words & {"type", "types"}:
            return _ok_tool("search_vehicle_masters", {"masterType": "types"}, lang, citations, started)
    if "search_system_logs" in permitted:
        if words & {"login"} and words & {"history", "log", "logs"}:
            return _ok_tool("search_system_logs", {"logType": "login_history"}, lang, citations, started)
        if words & {"data"} and words & {"audit", "audits"}:
            return _ok_tool("search_system_logs", {"logType": "data_audits"}, lang, citations, started)
        if words & {"error"} and words & {"log", "logs"}:
            return _ok_tool("search_system_logs", {"logType": "error_logs"}, lang, citations, started)

    # 3c. Expense search / summary / report
    if words & {"expense", "expenses", "selavu", "kharch", "kharcha"} or (
        words & {"diesel", "petrol", "fuel", "toll"} and (words & {"evlo", "how", "much", "total", "list", "show", "details", "detail", "check", "history", "summary", "give"} or "?" in (req.message or ""))
    ):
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
            elif "petrol" in words:
                args["query"] = "petrol"
            elif "toll" in words:
                args["query"] = "toll"
            return _ok_tool("search_expenses", args, lang, citations, started)

    # 4. Unsettled crew wages / driver list
    if words & {"unsettled", "pending"} and words & {"crew", "salary", "wage", "wages", "bata", "payout"}:
        if "get_unsettled_crew" in permitted:
            return _ok_tool("get_unsettled_crew", {}, lang, citations, started)

    # 3d. Excel / CSV / Text / Word / PDF / JSON bulk upload & data gathering guidance (zero cloud tokens)
    if (
        (words & {"excel", "xlsx", "csv", "tsv", "spreadsheet", "docx", "pdf", "json", "txt", "notepad", "whatsapp"})
        or (words & {"text", "note", "notes"} and words & {"upload", "import", "gather", "extract", "read", "paste", "add", "file"})
    ) and not (words & {"export", "download"} and not (words & {"template", "upload", "import", "gather"})):
        elapsed = max(1, int((time.perf_counter() - started) * 1000))
        return AiChatTurnResponse(
            status="final_answer",
            reply=(
                "**Import Data from Excel, CSV, Text, Word, PDF, JSON, or Pasted Notes:**\n"
                "1. Tap the **Import Data (Spreadsheet)** icon next to the camera button in the chat box.\n"
                "2. **Upload a file** (`.xlsx`, `.csv`, `.tsv`, `.txt`, `.md`, `.log`, `.json`, `.docx`, or text-based `.pdf`, up to 5 MB) **OR** switch to **Paste Text / Notes** to paste WhatsApp logs, SMS bills, or key-value notes.\n"
                "3. TRAMS AI automatically gathers rows for **Expenses**, **Vehicles**, **Implements**, **Clients**, **Drivers**, **Rate Cards**, and **Maintenance Records**.\n"
                "4. Review columns/rows, fix anything flagged, and click **Continue to Confirm**.\n"
                "5. Confirm the **orange preview card** (up to 50 rows per batch) — every record saves safely through your role permissions."
            ),
            detected_language=lang.detected_language,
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

    # 3e. Additional documents / attachments lookup guidance (never dumps to failing cloud providers)
    if (words & {"document", "documents", "attachment", "attachments"}) and not (words & {"job", "jobs", "rate", "salary", "maintenance"}):
        if words & {"driver", "drivers", "license", "licence"} and "search_drivers" in permitted:
            drv_q = _clean_lookup_q("driver", "drivers", "document", "documents", "additional", "attachment", "attachments", "license", "licence")
            return _ok_tool("search_drivers", {"query": drv_q} if drv_q else {}, lang, citations, started)
        if words & {"bill", "bills", "receipt", "expense", "expenses", "invoice"} and "search_expenses" in permitted:
            exp_args = dict(date_args)
            if veh_plate:
                exp_args["query"] = veh_plate
            return _ok_tool("search_expenses", exp_args, lang, citations, started)
        if veh_plate and "search_vehicles" in permitted:
            return _ok_tool("search_vehicles", {"query": veh_plate}, lang, citations, started)
        elapsed = max(1, int((time.perf_counter() - started) * 1000))
        return AiChatTurnResponse(
            status="final_answer",
            reply=(
                "**Where to manage Additional Documents in TRAMS:**\n"
                "- **Vehicle Documents** (RC, Insurance, Permit, Fitness): Open **Vehicles** → select a vehicle → **Documents**.\n"
                "- **Driver Documents** (Driving License / ID): Open **Drivers** → edit driver profile.\n"
                "- **Expense Bills & Receipts**: Open **Expenses** or tap the **camera icon** inside this chat to scan a bill, meter, or asset photo.\n\n"
                "Share a **vehicle number**, **driver name**, or **expense date** if you want me to check that record right away."
            ),
            detected_language=lang.detected_language,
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

    if (words & {"driver", "drivers"}) and not (words & {"salary", "wage", "wages", "bata", "payout", "unsettled", "pending", "role", "user", "users"}):
        drv_q = _clean_lookup_q("driver", "drivers", "license", "licence", "expiring", "expiry", "date", "dates", "phone", "number", "contact")
        if (
            words & {"list", "show", "search", "find", "view", "get", "give", "detail", "details", "info", "check", "expiring", "expiry", "license", "licence", "all", "phone", "number", "contact", "how", "many", "count", "total", "ethana"}
            or drv_q
        ) and "search_drivers" in permitted:
            return _ok_tool("search_drivers", {"query": drv_q} if drv_q else {}, lang, citations, started)

    # 4b. Plate RTO Decode / 3rd-Party AI Asset Spec Enrichment ("TN36AT4609 rto specs", "Tata Nexon EV details", "3rd party ai Swaraj 855")
    if "enrich_asset_specs" in permitted and (
        words & {"rto", "specs", "spec", "decode", "enrich", "third", "3rd", "party", "capacity", "horsepower"}
        or (bool(veh_plate) and bool(words & {"ev", "hybrid", "cng", "lpg", "plate", "fuel", "green", "yellow", "white", "black"}) and not (words & {"expense", "expenses", "diesel", "job", "jobs", "rate", "maintenance"}))
    ):
        en_args: dict[str, object] = {"query": (req.message or "")[:280], "useMultiAi": True}
        if veh_plate:
            en_args["vehicleNumber"] = veh_plate
        return _ok_tool("enrich_asset_specs", en_args, lang, citations, started)

    # 5. Vehicle / Brand / Implement lookup
    matched_brand_name = next((b_label for b_key, b_label in _KNOWN_BRAND_TOKENS.items() if b_key in words), None)
    veh_q_hint = _clean_lookup_q("vehicle", "vehicles", "fleet", "registered", "current", "available", "status", "km", "hours", "what", "which")
    if (
        (words & {"vehicle", "vehicles", "tractor", "lorry", "truck", "tipper", "jcb", "backhoe", "fleet"} or matched_brand_name)
        and not (words & {"job", "jobs", "maintenance", "maintance", "maintainance", "service", "skip", "not", "expense", "expenses", "diesel", "petrol", "rate", "salary", "payment"})
    ):
        if "search_vehicles" in permitted and (
            veh_plate
            or matched_brand_name
            or veh_q_hint
            or words & {"list", "show", "search", "find", "view", "get", "give", "status", "km", "hours", "detail", "details", "info", "registered", "all", "current", "check", "available", "what", "my", "how", "many", "count", "total", "ethana"}
            or words & {"tractor", "lorry", "truck", "tipper", "jcb", "backhoe"}
        ):
            if veh_plate:
                v_q = veh_plate
            elif matched_brand_name:
                # Prefer brand name alone so 'swarj tracter' matches 'Swaraj' cleanly in SQL LIKE search
                v_q = matched_brand_name
            else:
                v_q = veh_q_hint or ""
            return _ok_tool("search_vehicles", {"query": v_q}, lang, citations, started)

    imp_code_m = re.search(r"\b(IMP-\d+|\d+[A-Z]{2}\d{2,})\b", req.message or "", re.IGNORECASE)
    if (words & {"implement", "implements", "implementation", "kalappai", "rotator", "rotavator", "cultivator"} or imp_code_m) and "search_implements" in permitted:
        is_master_lookup = bool(words & {"master", "masters", "category", "categories"})
        imp_q = imp_code_m.group(1).upper() if imp_code_m else _clean_lookup_q("implement", "implements", "implementation", "master", "masters", "category", "categories", "asset", "assets")
        i_args: dict[str, object] = {}
        if is_master_lookup:
            i_args["kind"] = "masters"
        if imp_q:
            i_args["query"] = imp_q
        return _ok_tool("search_implements", i_args, lang, citations, started)

    # 6. Outstanding / Who-Owes-Me / Pending Payments, Collected Payments, Client Details & Rental Jobs
    low_msg = (corrected_msg or req.message or "").lower()
    has_owes_cue = bool(
        re.search(r"\b(?:who\s+owes|who\s+hasn'?t\s+paid|who\s+did\s+not\s+pay|client\s+dues?|customer\s+dues?|pending\s+payments?|unpaid\s+payments?|overdue\s+payments?|balance\s+payments?|receivables?|pending\s+collections?)\b", low_msg)
    )
    if has_owes_cue and not (words & {"salary", "wage", "wages", "driver", "crew", "bata"}):
        if "get_reports_summary" in permitted:
            return _ok_tool("get_reports_summary", {"reportType": "customer_outstanding", **date_args}, lang, citations, started)
        if "search_jobs" in permitted:
            return _ok_tool("search_jobs", {"unpaidOnly": True, **date_args}, lang, citations, started)

    if words & {"payment", "payments", "collection", "collections"} and not (words & {"salary", "wage", "bata", "pending", "unpaid", "overdue", "due", "balance", "bakki"}) and "search_job_payments" in permitted:
        p_args: dict[str, object] = dict(date_args)
        p_q = ctx_job_key or _clean_lookup_q("payment", "payments", "job", "jobs", "collection", "collections", "today", "yesterday", "month", "week")
        if p_q:
            p_args["query"] = p_q
        return _ok_tool("search_job_payments", p_args, lang, citations, started)

    has_unpaid_intent = bool(words & {"unpaid", "due", "outstanding", "bakki", "balance"} or ("not" in words and "paid" in words))
    has_client_kw = bool(words & {"client", "clients", "customer", "customers"})
    if (has_client_kw or (has_unpaid_intent and words & {"job", "jobs", "list", "show", "get", "give", "detail", "details", "info", "balance", "bakki", "due", "against", "evlo", "how", "much"})) and not (
        words & {"salary", "wage", "wages", "bata", "driver", "drivers", "crew", "report", "reports", "maintenance", "maintance", "service", "expense", "expenses", "diesel"}
    ):
        cleaned_cust = re.sub(
            r"\b(?:particular|specific|client|clients|customer|customers|against|for|of|the|job|jobs|detail|details|info|profile|statement|not|paid|payed|unpaid|pending|balance|due|outstanding|list|show|get|give|all|check|find|what|how|much|evlo|kodukkanum|tharanum|is|are|kaattu|sollu|bakki|phone|number|contact|please|pls|my|our)\b",
            " ",
            corrected_msg or req.message or "",
            flags=re.IGNORECASE,
        )
        cleaned_cust = re.sub(r"[:,\-?]+", " ", cleaned_cust)
        kept_cust = [tok for tok in cleaned_cust.split() if not is_fuzzy_domain_noise_word(tok)]
        cleaned_cust = re.sub(r"\s+", " ", " ".join(kept_cust)).strip()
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

    if (words & {"job", "jobs"} or ctx_job_key) and not (words & {"payment", "payments"}) and "search_jobs" in permitted:
        args = dict(date_args)
        if ctx_job_key:
            args["query"] = ctx_job_key
        elif veh_plate:
            args["query"] = veh_plate
        else:
            jq = _clean_lookup_q("job", "jobs", "rental", "order", "orders", "today", "yesterday", "month", "week")
            if jq:
                args["query"] = jq
        return _ok_tool("search_jobs", args, lang, citations, started)

    # 7. Maintenance records
    if words & {"maintenance", "maintance", "maintainance", "maintaince", "service"} and (
        words & {"history", "records", "record", "list", "last", "due", "check", "give", "detail", "details", "show", "view", "get", "status", "info"}
        or veh_plate
        or imp_code_m
    ):
        if "get_maintenance_records" in permitted:
            args = dict(date_args)
            if veh_plate:
                args["query"] = veh_plate
            elif imp_code_m:
                args["query"] = imp_code_m.group(1).upper()
            else:
                mq = _clean_lookup_q("maintenance", "maintance", "maintainance", "maintaince", "service", "due", "last", "today", "yesterday", "month", "week")
                if mq:
                    args["query"] = mq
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

    # 10. Bare 1-3 word entity name lookup (e.g. "saraj", "sawraj", "kavinkumar", "kavein kumar", "kavin", "kumar")
    bare_raw = (req.message or "").strip()
    bare_tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-_]*", bare_raw)
    if (
        "search_entities" in permitted
        and "?" not in bare_raw
        and not re.search(r"[\u0B80-\u0BFF\u0900-\u097F]", bare_raw)
        and 1 <= len(bare_tokens) <= 3
        and len(bare_raw) >= 3
        and not all(tok.isdigit() for tok in bare_tokens)
        and not any(tok.lower() in _NON_ENTITY_STOPWORDS for tok in bare_tokens)
        and not any(tok.lower() in _WRITE_EXCLUDES for tok in bare_tokens)
        and not lang.resolved_dates
    ):
        bare_q = _clean_lookup_q("name", "profile", "info", "detail", "details") or corrected_msg or bare_raw
        return _ok_tool("search_entities", {"query": bare_q}, lang, citations, started)

    return None
