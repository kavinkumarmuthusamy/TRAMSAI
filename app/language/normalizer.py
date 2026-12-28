import re
from dataclasses import dataclass
from datetime import date, timedelta

_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
_HINDI_RE = re.compile(r"[\u0900-\u097F]")

_TANGLISH_LEXICON: dict[str, str] = {
    "nethu": "yesterday",
    "neththu": "yesterday",
    "innaiku": "today",
    "innaikki": "today",
    "inniku": "today",
    "indru": "today",
    "naalai": "tomorrow",
    "nalai": "tomorrow",
    "evlo": "how much",
    "evalavu": "how much",
    "yevlo": "how much",
    "ethana": "how many",
    "vandi": "vehicle",
    "vevhicel": "vehicle",
    "vevicel": "vehicle",
    "vehicel": "vehicle",
    "vechicle": "vehicle",
    "vahicle": "vehicle",
    "gadi": "vehicle",
    "gaadi": "vehicle",
    "selavu": "expense",
    "kalavu": "expense",
    "karchu": "expense",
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
    "kuduthu": "paid",
    "koduthu": "paid",
    "sambalam": "salary",
    "bata": "incentive bata",
    "batta": "incentive bata",
    "settle": "settle payout",
    "vela": "job",
    "velai": "job",
    "vaadagai": "rental job",
    "waada": "rental job",
    "customer": "customer",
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
    "rotator": "rotator implement",
    "loader": "loader",
    "unloader": "unloader",
    "aalu": "staff helper",
    "naal": "daily",
    "maasam": "month",
    "masam": "month",
    "vaaram": "week",
    "uruvakku": "create",
    "podunga": "add",
    "kaattu": "show",
    "kaattunga": "show",
    "sollunga": "show",
    "kodunga": "give",
    "maathunga": "update",
    "vaangu": "collect",
    "driver": "driver",
    "diesel": "diesel",
    "petrol": "petrol",
    "reading": "meter reading",
    "meter": "meter reading",
    "iruku": "is there",
    "irukka": "is there",
    "sollu": "show",
    "kaatu": "show",
    "kudu": "give",
    "paaru": "check",
    "enna": "what",
    "ella": "all",
    "motham": "total",
    "total": "total",
}

_TAMIL_HINTS: dict[str, str] = {
    "நேற்று": "yesterday",
    "இன்று": "today",
    "நாளை": "tomorrow",
    "எவ்வளவு": "how much",
    "செலவு": "expense",
    "வாகனம்": "vehicle",
    "வண்டி": "vehicle",
    "டீசல்": "diesel",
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
    "சொல்லு": "show",
    "காட்டு": "show",
    "என்ன": "what",
    "பட்டியல்": "list",
    "ஓட்டுநர்": "driver",
    "சம்பளம்": "salary",
    "கட்டணம்": "payment",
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
    hint = _INDIAN_CURRENCY_COMMA_RE.sub(r"\1\2", raw)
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
    if any(k in low_hint for k in ("yesterday", "nethu", "neththu", "நேற்று", "कल")):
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
