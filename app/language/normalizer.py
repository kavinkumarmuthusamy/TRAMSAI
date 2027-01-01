import re
from dataclasses import dataclass
from datetime import date, timedelta

from app.language.fuzzy_corrector import correct_fleet_text

_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
_HINDI_RE = re.compile(r"[\u0900-\u097F]")

_TANGLISH_LEXICON: dict[str, str] = {
    "nethu": "yesterday",
    "neththu": "yesterday",
    "mundhanaal": "day before yesterday",
    "munnaal": "day before yesterday",
    "innaiku": "today",
    "innaikki": "today",
    "inniku": "today",
    "indru": "today",
    "naalai": "tomorrow",
    "nalai": "tomorrow",
    "pona": "last previous",
    "indha": "this current",
    "andha": "that",
    "evlo": "how much",
    "evalavu": "how much",
    "yevlo": "how much",
    "ethana": "how many",
    "eppo": "when",
    "eppothu": "when",
    "epdi": "how",
    "eppadi": "how",
    "ethu": "which",
    "edhu": "which",
    "yaar": "who",
    "yaaru": "who",
    "enga": "where",
    "vandi": "vehicle",
    "vevhicel": "vehicle",
    "vevicel": "vehicle",
    "vehicel": "vehicle",
    "vechicle": "vehicle",
    "vahicle": "vehicle",
    "tracter": "tractor",
    "traktor": "tractor",
    "lory": "lorry",
    "laari": "lorry",
    "gadi": "vehicle",
    "gaadi": "vehicle",
    "selavu": "expense",
    "selav": "expense",
    "expence": "expense",
    "expences": "expenses",
    "expanse": "expense",
    "kalavu": "expense",
    "karchu": "expense",
    "kharch": "expense",
    "kharcha": "expense",
    "desiel": "diesel",
    "disel": "diesel",
    "deisel": "diesel",
    "maintance": "maintenance",
    "maintainance": "maintenance",
    "maintaince": "maintenance",
    "maintanence": "maintenance",
    "recode": "record",
    "recod": "record",
    "maathu": "update",
    "mathu": "update",
    "maatr": "update",
    "podu": "add",
    "pottu": "add",
    "poda": "add",
    "podunga": "add",
    "seru": "add",
    "pannu": "create",
    "entry": "create entry",
    "register": "create",
    "thooku": "delete",
    "neeku": "delete",
    "kaasu": "payment",
    "panam": "payment",
    "kattu": "pay",
    "vanthuchu": "payment received",
    "vandhuchu": "payment received",
    "vandhucha": "payment received?",
    "kuduthu": "paid",
    "koduthu": "paid",
    "payed": "paid",
    "balence": "balance",
    "blnce": "balance",
    "baakki": "balance",
    "sambalam": "salary",
    "salry": "salary",
    "salery": "salary",
    "salaray": "salary",
    "bata": "incentive bata",
    "batta": "incentive bata",
    "settle": "settle payout",
    "vela": "job",
    "velai": "job",
    "vaadagai": "rental job",
    "waada": "rental job",
    "customer": "customer",
    "custmer": "customer",
    "customr": "customer",
    "clint": "client",
    "cleint": "client",
    "katchi": "customer",
    "bill": "expense bill",
    "rasheed": "receipt",
    "service": "maintenance service",
    "oil": "oil change maintenance",
    "manineram": "hours",
    "roobai": "INR",
    "ku": "for",
    "kku": "for",
    "la": "in",
    "kooli": "wage salary",
    "varavu": "received payment",
    "kadan": "balance pending",
    "kalappai": "cultivator implement",
    "kalapai": "cultivator implement",
    "rotator": "rotator implement",
    "rotavator": "rotator implement",
    "rottavator": "rotator implement",
    "loader": "loader",
    "unloader": "unloader",
    "aalu": "staff helper",
    "naal": "daily",
    "maasam": "month",
    "masam": "month",
    "vaaram": "week",
    "uruvakku": "create",
    "kaattu": "show",
    "kaattunga": "show",
    "sollunga": "show",
    "kodunga": "give",
    "maathunga": "update",
    "vaangu": "collect",
    "paakanum": "check",
    "driver": "driver",
    "diesel": "diesel",
    "petrol": "petrol",
    "reading": "meter reading",
    "meter": "meter reading",
    "iruku": "is there",
    "irukka": "is there",
    "irukku": "is there",
    "iruka": "is there",
    "venum": "need",
    "vendaam": "skip",
    "venam": "skip",
    "illai": "no",
    "illa": "no",
    "pannala": "not done",
    "sollu": "show",
    "kaatu": "show",
    "kudu": "give",
    "paaru": "check",
    "enna": "what",
    "ella": "all",
    "ellaam": "all",
    "motham": "total",
    "mothama": "total",
    "total": "total",
    "detials": "details",
    "dtails": "details",
    "deails": "details",
    "lsit": "list",
    "conform": "confirm",
    "sari": "confirm",
    "seri": "confirm",
    "aama": "confirm",
    "ama": "confirm",
    "mazhai": "rain weather",
    "malai": "rain weather",
    "vaanilai": "weather forecast",
    "vanilai": "weather forecast",
    "dhooram": "distance",
    "mailege": "mileage",
    "milege": "mileage",
    "vidumurai": "holiday",
    "chassis": "vin chassis",
    "pin": "pincode",
    "vanakkam": "hello help",
    "namaste": "hello help",
    "mudiyuma": "can you",
    "yaarukku": "for whom",
    "kudukkanum": "need to pay balance",
    "tharanum": "need to pay balance",
    "vaanganum": "need to collect balance",
    "varanum": "pending balance",
    "aagum": "will cost",
    "aachu": "total happened",
    "pottuten": "added",
    "kuduthuten": "paid",
    "eduthuten": "withdrew",
    "baki": "unpaid balance",
    "baaki": "unpaid balance",
    "udhar": "unpaid balance",
    "kamai": "revenue income",
    "munafa": "profit",
    "nuksan": "loss",
    "bhada": "rental job",
    "kiraya": "rental job",
    "marammat": "maintenance",
    "hisab": "calculate summary",
    "tanki": "fuel tank",
    "paisa": "payment money",
    "mila": "received",
    "mausum": "weather forecast",
    "kanakku": "calculate summary",
}

_TAMIL_HINTS: dict[str, str] = {
    "நேற்று": "yesterday",
    "முந்தாநாள்": "day before yesterday",
    "இன்று": "today",
    "நாளை": "tomorrow",
    "மாதம்": "month",
    "வாரம்": "week",
    "போன மாதம்": "last month",
    "எவ்வளவு": "how much",
    "செலவு": "expense",
    "வாகனம்": "vehicle",
    "வண்டி": "vehicle",
    "டிராக்டர்": "tractor",
    "லாரி": "lorry",
    "டீசல்": "diesel",
    "பெட்ரோல்": "petrol",
    "மாற்று": "update",
    "சேர்": "add",
    "போடு": "add",
    "பதிவு": "entry",
    "உருவாக்கு": "create",
    "நீக்கு": "delete",
    "சம்பளம்": "salary",
    "பட்டா": "bata incentive",
    "கட்டணம்": "payment",
    "செலுத்து": "pay",
    "வாடிக்கையாளர்": "customer",
    "வேலை": "job",
    "வாடகை": "rental job",
    "பராமரிப்பு": "maintenance",
    "பில்": "bill",
    "மணி": "hours",
    "ரேட் கார்டு": "rate card",
    "சொல்லு": "show",
    "காட்டு": "show",
    "என்ன": "what",
    "பட்டியல்": "list",
    "ஓட்டுநர்": "driver",
    "பாக்கி": "unpaid balance",
    "வானிலை": "weather forecast",
    "மழை": "rain weather",
    "தூரம்": "distance route",
    "பின்கோடு": "pincode",
    "மைலேஜ்": "mileage",
    "விடுமுறை": "holiday",
    "லாபம்": "profit",
    "நஷ்டம்": "loss",
    "கணக்கு": "calculate summary",
    "வணக்கம்": "hello help",
}

_HINDI_HINTS: dict[str, str] = {
    "कल": "yesterday",
    "आज": "today",
    "कितना": "how much",
    "कितने": "how many",
    "खर्च": "expense",
    "खर्चा": "expense",
    "गाड़ी": "vehicle",
    "डीजल": "diesel",
    "बिल": "bill",
    "बदलो": "update",
    "जोड़ो": "add",
    "बनाओ": "create",
    "एंट्री": "entry",
    "हटाओ": "delete",
    "वेतन": "salary",
    "भत्ता": "bata incentive",
    "भुगतान": "payment",
    "जमा": "received",
    "ग्राहक": "customer",
    "किराया": "rental job",
    "मरम्मत": "maintenance",
    "घंटे": "hours",
    "दिखाओ": "show",
    "सूची": "list",
    "ड्राइवर": "driver",
    "मौसम": "weather forecast",
    "बारिश": "rain weather",
    "दूरी": "distance route",
    "पिनकोड": "pincode",
    "छुट्टी": "holiday",
    "मुनाफा": "profit",
    "नुकसान": "loss",
    "बाकी": "unpaid balance",
    "बकाया": "unpaid balance",
    "हिसाब": "calculate summary",
    "नमस्ते": "hello help",
}

_INDIAN_CURRENCY_COMMA_RE = re.compile(r"(\d),(\d)")


@dataclass(frozen=True)
class LanguageAnalysis:
    detected_language: str
    reply_language_label: str
    normalized_english_hint: str
    resolved_dates: tuple[str, ...]
    tanglish_terms_matched: tuple[str, ...]


def normalize_user_query(text: str, requested_language: str, reference_date_iso: str) -> LanguageAnalysis:
    raw = text.strip()
    try:
        ref_date = date.fromisoformat(reference_date_iso)
    except ValueError:
        ref_date = date.today()

    tokens = re.findall(r"[A-Za-z0-9\-]+", raw.lower())
    tanglish_hits = [tok for tok in tokens if tok in _TANGLISH_LEXICON and tok not in {"driver", "diesel", "petrol", "meter", "reading", "total"}]

    if _TAMIL_RE.search(raw):
        detected = "ta"
    elif _HINDI_RE.search(raw):
        detected = "hi"
    elif tanglish_hits:
        detected = "tanglish"
    elif requested_language and requested_language != "auto":
        detected = requested_language.lower()
    else:
        detected = "en"

    # Explicit user preference overrides auto-detection for response phrasing when non-auto.
    effective_lang = detected
    if requested_language and requested_language != "auto":
        req = requested_language.lower()
        if not (req == "ta" and tanglish_hits):
            effective_lang = req

    # Expand Tanglish/Tamil/Hindi terms into clean English semantic hints
    # Apply safe spelling & voice-mishear correction while preserving Tamil/Hindi scripts, plates, codes & names
    hint = correct_fleet_text(_INDIAN_CURRENCY_COMMA_RE.sub(r"\1\2", raw))
    # Only expand 'mani' to hours when preceded by a digit (so the Tamil name 'Mani' stays intact)
    hint = re.sub(r"\b(\d+(?:\.\d+)?)\s*mani\b", r"\1 hours", hint, flags=re.IGNORECASE)
    for term, eng in _TAMIL_HINTS.items():
        if term in hint:
            hint = hint.replace(term, f"{term} ({eng})")
    for term, eng in _HINDI_HINTS.items():
        if term in hint:
            hint = hint.replace(term, f"{term} ({eng})")

    def _replace_tanglish(match: re.Match[str]) -> str:
        word = match.group(0)
        low = word.lower()
        if low in _TANGLISH_LEXICON and low not in {"driver", "diesel", "petrol", "meter", "reading", "total"}:
            return f"{word} ({_TANGLISH_LEXICON[low]})"
        return word

    if tanglish_hits:
        hint = re.sub(r"\b[A-Za-z]+\b", _replace_tanglish, hint)

    resolved_dates: list[str] = []
    low_hint = hint.lower()
    if any(k in low_hint for k in ("day before yesterday", "mundhanaal", "munnaal", "முந்தாநாள்")):
        dby = (ref_date - timedelta(days=2)).isoformat()
        resolved_dates.append(f"day_before_yesterday={dby}")
    low_hint_no_dby = low_hint.replace("day before yesterday", " ")
    if any(k in low_hint_no_dby for k in ("yesterday", "nethu", "neththu", "நேற்று", "कल")):
        yesterday = (ref_date - timedelta(days=1)).isoformat()
        resolved_dates.append(f"yesterday={yesterday}")
    if any(k in low_hint for k in ("today", "innaiku", "innaikki", "inniku", "indru", "இன்று", "आज")):
        today_s = ref_date.isoformat()
        resolved_dates.append(f"today={today_s}")
    if any(k in low_hint for k in ("tomorrow", "naalai", "nalai", "நாளை")):
        tmr = (ref_date + timedelta(days=1)).isoformat()
        resolved_dates.append(f"tomorrow={tmr}")

    if resolved_dates:
        hint = f"{hint} [Resolved dates relative to {ref_date.isoformat()}: {', '.join(resolved_dates)}]"

    labels = {
        "en": "English",
        "ta": "Tamil (தமிழ்)",
        "hi": "Hindi (हिन्दी)",
        "tanglish": "Tanglish (friendly Tamil+English)",
    }

    return LanguageAnalysis(
        detected_language=effective_lang,
        reply_language_label=labels.get(effective_lang, "English"),
        normalized_english_hint=hint,
        resolved_dates=tuple(resolved_dates),
        tanglish_terms_matched=tuple(tanglish_hits),
    )
