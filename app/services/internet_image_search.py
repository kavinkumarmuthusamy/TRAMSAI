from __future__ import annotations

import asyncio
import hashlib
import hmac
import html
import ipaddress
import os
import re
import secrets
import time
from typing import Literal
from urllib.parse import quote, urlparse

import httpx

ImplementPhotoMode = Literal["without_vehicle", "with_vehicle"]

# Simple 30-minute in-memory TTL cache to prevent Openverse/Wikimedia 429 bursts
_CACHE_TTL_SECONDS = 1800.0
_CACHE_MAX_ENTRIES = 256
_SEARCH_CACHE: dict[str, tuple[float, list[str]]] = {}
_OPENVERSE_COOLDOWN_UNTIL: float = 0.0

# Strict allowlist & bounded cache for browser-safe Wikimedia image proxy (Wikimedia returns HTTP 403 to browser UAs)
_PROXY_ALLOWED_HOSTS: frozenset[str] = frozenset({"upload.wikimedia.org", "thumb.wikimedia.org"})
_PROXY_MAX_BYTES = 4 * 1024 * 1024
_PROXY_CACHE_MAX_BYTES = 24 * 1024 * 1024
_PROXY_CACHE_MAX_ITEMS = 64
_PROXY_CACHE_TTL = 3600.0
_PROXY_BYTE_CACHE: dict[str, tuple[float, str, bytes]] = {}
_PROXY_CACHE_BYTES = 0
_PROXY_PUBLIC_BASE_URL = ""
_PROXY_SECRET: bytes = secrets.token_bytes(32)


def configure_catalog_image_proxy(public_base_url: str | None, secret: str | None) -> None:
    """Configure signed proxy URL rewriting for Wikimedia images (auto-uses RENDER_EXTERNAL_URL on Render)."""
    global _PROXY_PUBLIC_BASE_URL, _PROXY_SECRET
    _PROXY_PUBLIC_BASE_URL = (public_base_url or "").strip().rstrip("/")
    clean_secret = (secret or "").strip()
    if clean_secret:
        _PROXY_SECRET = hashlib.sha256(f"tramsai-img-proxy:{clean_secret}".encode("utf-8")).digest()


def _sign_proxy_target(target_url: str) -> str:
    return hmac.new(_PROXY_SECRET, target_url.encode("utf-8"), hashlib.sha256).hexdigest()[:32]


def is_proxy_target_allowed(target_url: str) -> bool:
    if not is_clean_catalog_image_url(target_url):
        return False
    host = (urlparse(target_url).hostname or "").lower().strip(".")
    return host in _PROXY_ALLOWED_HOSTS


def maybe_wrap_catalog_image_url(url: str) -> str:
    """Wrap Wikimedia URLs through TRAMSAI's signed proxy when a public base URL is configured."""
    if not _PROXY_PUBLIC_BASE_URL or not _PROXY_PUBLIC_BASE_URL.startswith(("https://", "http://")):
        return url
    if not is_proxy_target_allowed(url):
        return url
    sig = _sign_proxy_target(url)
    return f"{_PROXY_PUBLIC_BASE_URL}/api/v1/catalog-image?url={quote(url, safe='')}&sig={sig}"


def verify_proxy_signature(target_url: str, sig: str) -> bool:
    if not target_url or not sig:
        return False
    expected = _sign_proxy_target(target_url)
    return hmac.compare_digest(sig.strip().lower(), expected.lower())


async def fetch_proxied_catalog_image(target_url: str, sig: str) -> tuple[int, str, bytes]:
    """Safely fetch an HMAC-signed, allowlisted Wikimedia image using an honest app User-Agent."""
    global _PROXY_CACHE_BYTES
    if not verify_proxy_signature(target_url, sig):
        return 403, "text/plain", b"Invalid image signature."
    if not is_proxy_target_allowed(target_url):
        return 400, "text/plain", b"Host not permitted."

    now = time.monotonic()
    cached = _PROXY_BYTE_CACHE.get(target_url)
    if cached and (now - cached[0]) <= _PROXY_CACHE_TTL:
        return 200, cached[1], cached[2]

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(8.0, connect=3.0),
            follow_redirects=False,
            headers=_DEFAULT_HEADERS,
        ) as client:
            resp = await client.get(target_url)
            if resp.status_code != 200:
                return 502, "text/plain", b"Upstream image unavailable."
            ctype = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
            if not ctype.startswith("image/") or "svg" in ctype:
                return 502, "text/plain", b"Invalid upstream content type."
            body = resp.content
            if not body or len(body) > _PROXY_MAX_BYTES:
                return 502, "text/plain", b"Image too large."

            # Evict oldest entries when bounded memory limit is reached
            while _PROXY_BYTE_CACHE and (
                len(_PROXY_BYTE_CACHE) >= _PROXY_CACHE_MAX_ITEMS
                or (_PROXY_CACHE_BYTES + len(body)) > _PROXY_CACHE_MAX_BYTES
            ):
                oldest_k = min(_PROXY_BYTE_CACHE.items(), key=lambda kv: kv[1][0])[0]
                _, _, old_b = _PROXY_BYTE_CACHE.pop(oldest_k)
                _PROXY_CACHE_BYTES = max(0, _PROXY_CACHE_BYTES - len(old_b))

            _PROXY_BYTE_CACHE[target_url] = (now, ctype, body)
            _PROXY_CACHE_BYTES += len(body)
            return 200, ctype, body
    except Exception:
        return 502, "text/plain", b"Failed to fetch image."

_BLOCKED_DOMAINS: tuple[str, ...] = (
    "shutterstock.com",
    "istockphoto.com",
    "alamy.com",
    "dreamstime.com",
    "123rf.com",
    "depositphotos.com",
    "gettyimages.com",
    "vecteezy.com",
    "stock.adobe.com",
    "pinterest.com",
    "pinimg.com",
    "fbsbx.com",
    "fbcdn.net",
    "wikimedia.org/wiki/Special:",
    "youtube.com",
    "youtu.be",
)

_SKIP_URL_TOKENS: tuple[str, ...] = (
    ".svg",
    ".gif",
    ".ico",
    ".avif",
    "favicon",
    "sprite",
    "placeholder",
    "avatar",
    "flag_of_",
    "map_of_",
    "locator_map",
    "signature",
    "barcode",
    "qrcode",
    "logo-",
    "/logo",
    "_logo",
)

_OFF_TOPIC_TOKENS: tuple[str, ...] = (
    "flower",
    "tulip",
    "rose",
    "garden",
    "blossom",
    "bouquet",
    "daffodil",
    "flora",
    "petal",
    "strawberry",
    "pallet jack",
    "red kite",
    "cattle",
    "rppc",
    "antique",
    "vintage",
    "museum",
    "historical",
    "191",
    "192",
    "193",
    "194",
    "wallpaper",
    "spring_season",
    "spring cultivation",
    "easter",
    "portrait",
    "selfie",
    "wedding",
    "tourist",
    "quitus",
    "diagram",
    "flowchart",
    "infographic",
    "chart",
    "graph",
    "numbers of",
    "statistics",
    "population",
    "cartoon",
    "clipart",
    "painting",
    "drawing",
    "vector",
    "illustration",
    "comic",
    "statue",
    "monument",
    "building",
    "street",
    "church",
    "cathedral",
    "temple",
    "food",
    "recipe",
    "makeup",
    "fashion",
    "daaru",
    "bmw",
    "minister",
    "secretary",
    "sushma",
    "politician",
    "abhiyan",
    "protest",
    "parade",
    "flood",
    "bus stand",
    "construction",
    "waste track",
    "nature-tk",
    "railway station",
    "weinflasche",
    "blocked path",
    "terraces",
    "rusting",
    "rusty",
    "lccn",
    "disambiguation",
    "musée",
    "hand cultivator",
    "hand_cultivator",
    "saxony",
    "dohna",
    "headquarters",
    "corporate building",
    "factory",
    "assembly plant",
    "signboard",
    "history center",
    "fortepan",
    "heritage",
    "archival",
    "walk-behind",
    "walk behind",
    "motorotary",
    "moto rotary",
    "cedrus",
    "krot",
    "stamp",
    "stampsheet",
    "missile",
    "fly tipping",
    "boat trailer",
    "boat_trailer",
    "yacht",
    "camper",
    "caravan",
    "bhawan",
    "world tour",
    "tumbled over",
    "accident",
    "crash",
    "barefoot",
    "sari",
    "gas station",
)

_GENERIC_NOISE_WORDS: frozenset[str] = frozenset({
    "unknown",
    "other",
    "general",
    "n/a",
    "na",
    "none",
    "auto",
    "new",
    "old",
    "mini",
    "small",
    "big",
    "heavy",
    "light",
    "super",
    "pro",
    "plus",
    "max",
    "red",
    "blue",
    "green",
    "yellow",
    "black",
    "white",
    "orange",
    "spring",
    "loaded",
    "blade",
    "type",
    "model",
    "series",
    "vehicle",
    "implement",
    "asset",
    "machine",
    "work",
    "works",
    "engineering",
    "private",
    "carrier",
    "fe",
    "di",
    "ev",
    "hp",
    "v2",
    "ac",
    "4wd",
    "2wd",
})

_IMPLEMENT_SUBTYPE_WORDS: tuple[str, ...] = (
    "gear drive",
    "chain drive",
    "multi speed",
    "single speed",
    "side shift",
    "hydraulic",
    "reversible",
    "duck foot",
    "duckfoot",
    "spring loaded",
    "rigid",
    "heavy duty",
    "mini",
    "half cage",
    "full cage",
    "tipping",
    "laser",
    "rotary",
    "gyro",
    "disc",
)

_IMPLEMENT_BRAND_TOKENS: frozenset[str] = frozenset({
    "sv", "sri vela", "shaktiman", "fieldking", "maschio", "gaspardo", "garud",
    "lemken", "landforce", "dasmesh", "sonalika", "mahindra", "swaraj", "kubota",
    "john deere", "deere", "captain", "ks", "jagatjit", "paramount", "beroni",
    "bullagro", "khedut", "kartar", "new holland", "massey", "vst", "tafe", "eicher",
})

_COLOR_WORDS: frozenset[str] = frozenset({
    "green", "red", "blue", "yellow", "orange", "white", "black", "grey", "gray", "silver",
})

_STANDALONE_PRODUCT_HINTS: tuple[str, ...] = (
    "imimg.com",
    "indiamart",
    "tradeindia",
    "exportersindia",
    "fieldking",
    "shaktiman",
    "maschio",
    "tractorjunction",
    "tractorkarvan",
    "tractorguru",
    "khetigaadi",
    "agrimart",
    "mahindra",
    "sonalika",
    "lemken",
    "landforce",
    "dasmesh",
    "garud",
    "captain",
    "sv rotavator",
    "sri vela",
    "compact",
    "white background",
    "isolated",
    "product",
    "catalog",
    "rigid",
    "duck foot",
    "gear drive",
    "side shift",
    "hydraulic",
    ".png",
)

_FIELD_ACTION_SIGNALS: tuple[str, ...] = (
    "in field",
    "in the field",
    "working",
    "pulling",
    "ploughing",
    "plowing",
    "rotavating",
    "harrowing",
    "puddling",
    "mounted",
    "alley",
    "tractor",
    "farmer",
    "farming",
)

# (match_keywords, paid_api_standalone_tpl, paid_api_with_veh_tpl, open_api_queries, relevance_anchors)
_CANONICAL_IMPLEMENT_RULES: list[tuple[tuple[str, ...], str, str, list[str], list[str]]] = [
    (
        ("rotavator", "rotator", "rotary tiller", "rototiller"),
        "rotavator rotary tiller machine white background product",
        "tractor with rotavator working in field",
        ["rotary tiller", "rotavator", "rotary cultivator", "power tiller"],
        ["rotavator", "rotary tiller", "rototiller", "rotavating", "rotary cultivator", "power tiller", "tiller"],
    ),
    (
        ("spring",),
        "{tyne}tyne spring loaded cultivator white background product",
        "tractor pulling {tyne}tyne spring cultivator in field",
        ["spring tine cultivator", "field cultivator", "cultivator"],
        ["cultivator", "spring tine", "field cultivator", "grubber", "tyne", "tine"],
    ),
    (
        ("duck foot", "duckfoot", "rigid", "kalappai", "kalapai", "tyne", "tine", "cultivator"),
        "{tyne}tyne rigid duck foot cultivator white background product",
        "tractor pulling {tyne}tyne cultivator in field",
        ["spring tine cultivator", "field cultivator", "cultivator"],
        ["cultivator", "spring tine", "duck foot", "rigid", "tyne", "tine", "kalappai", "grubber"],
    ),
    (
        ("reversible", "mb plough", "mb plow", "moldboard"),
        "reversible hydraulic mb plough white background product",
        "tractor pulling reversible plough in field",
        ["reversible plough", "tractor plough"],
        ["plough", "plow", "moldboard", "reversible"],
    ),
    (
        ("disc plough", "disc plow"),
        "disc plough agricultural implement white background product",
        "tractor with disc plough in field",
        ["disc plough", "tractor plough"],
        ["disc plough", "disc plow", "plough", "plow"],
    ),
    (
        ("harrow",),
        "disc harrow agricultural implement white background product",
        "tractor pulling disc harrow in field",
        ["disc harrow"],
        ["harrow", "disc"],
    ),
    (
        ("plough", "plow"),
        "agricultural plough implement white background product",
        "tractor ploughing in field",
        ["tractor plough", "plough"],
        ["plough", "plow", "cultivator"],
    ),
    (
        ("trailer", "trolley"),
        "hydraulic tipping trailer trolley white background product",
        "tractor pulling hydraulic trailer trolley",
        ["agricultural tipper trailer", "tipping trailer", "dump trailer"],
        ["trailer", "trolley", "tipper", "wagon", "agroliner"],
    ),
    (
        ("leveller", "leveler"),
        "laser land leveller implement white background product",
        "tractor with land leveller in field",
        ["land leveller", "tractor grader"],
        ["leveller", "leveler", "grader", "scraper"],
    ),
    (
        ("loader", "bucket"),
        "front end loader attachment white background product",
        "tractor with front end loader bucket",
        ["front end loader tractor"],
        ["loader", "bucket"],
    ),
    (
        ("seeder", "seed drill", "planter"),
        "seed drill planter implement white background product",
        "tractor pulling seed drill planter in field",
        ["seed drill"],
        ["seeder", "seed drill", "planter"],
    ),
    (
        ("sprayer",),
        "agricultural boom sprayer white background product",
        "tractor with boom sprayer in field",
        ["boom sprayer tractor"],
        ["sprayer"],
    ),
]

_IMPLEMENT_WIKIMEDIA_CATEGORIES: list[tuple[tuple[str, ...], list[str]]] = [
    (("rotavator", "rotator", "rotary tiller", "rototiller"), ["Category:Rotary tillers"]),
    (("spring", "duck foot", "duckfoot", "rigid", "kalappai", "kalapai", "tyne", "tine", "cultivator"), ["Category:Cultivators"]),
    (("disc plough", "disc plow", "reversible", "mb plough", "mb plow", "moldboard", "plough", "plow"), ["Category:Disc ploughs", "Category:Ploughs"]),
    (("harrow",), ["Category:Disk harrows", "Category:Harrows"]),
    (("trailer", "trolley"), ["Category:Dump trailers"]),
    (("seeder", "seed drill", "planter"), ["Category:Seed drills"]),
    (("sprayer",), ["Category:Sprayers"]),
]

_VEHICLE_BRAND_WIKIMEDIA_CATEGORIES: dict[str, str] = {
    "swaraj": "Category:Swaraj tractors",
    "mahindra": "Category:Mahindra tractors",
    "sonalika": "Category:Sonalika tractors",
    "john deere": "Category:John Deere tractors",
    "massey": "Category:Massey Ferguson tractors",
    "new holland": "Category:New Holland tractors",
    "kubota": "Category:Kubota tractors",
    "eicher": "Category:Eicher tractors",
    "tafe": "Category:TAFE tractors",
}

_DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": "TRAMS-Fleet-Catalog/1.0 (https://trams.app)",
    "Accept": "application/json,text/html",
    "Accept-Language": "en-IN,en;q=0.9",
}


def is_clean_catalog_image_url(url: str | None) -> bool:
    """Validate that a candidate URL is a public HTTPS raster photo URL without stock watermarks."""
    if not url or not isinstance(url, str):
        return False
    candidate = html.unescape(url.strip())
    if len(candidate) < 12 or len(candidate) > 600:
        return False

    try:
        parsed = urlparse(candidate)
    except ValueError:
        return False

    if parsed.scheme.lower() != "https" or not parsed.hostname:
        return False

    host = parsed.hostname.lower().strip(".")
    if host in {"localhost", "127.0.0.1", "0.0.0.0"} or host.endswith(".local") or host.endswith(".internal"):
        return False
    try:
        ip_obj = ipaddress.ip_address(host)
        if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved:
            return False
    except ValueError:
        pass

    if any(bad in host for bad in _BLOCKED_DOMAINS):
        return False

    lower_full = candidate.lower()
    if any(tok in lower_full for tok in _SKIP_URL_TOKENS):
        return False
    if any(tok in lower_full for tok in _OFF_TOPIC_TOKENS):
        return False

    path_lower = parsed.path.lower()
    has_raster_ext = any(ext in path_lower for ext in (".jpg", ".jpeg", ".png", ".webp"))
    is_trusted_cdn = (
        ("upload.wikimedia.org/wikipedia/" in lower_full and not path_lower.endswith(".svg"))
        or ("thumb.wikimedia.org/wikipedia/" in lower_full and not path_lower.endswith(".svg"))
        or ("live.staticflickr.com/" in lower_full)
        or ("imimg.com/" in lower_full)
    )
    return has_raster_ext or is_trusted_cdn or ("format=" in parsed.query.lower() and "svg" not in lower_full)


def _extract_tyne_prefix(text: str) -> str:
    m = re.search(r"\b(\d{1,2})\s*-?\s*(?:tyne|tine|row|furrow|disc)\b", text.lower())
    return f"{m.group(1)} " if m else ""


def _extract_detail_tokens(text: str) -> tuple[list[str], list[str], list[str]]:
    low = (text or "").lower()
    brands = [b for b in _IMPLEMENT_BRAND_TOKENS if re.search(rf"\b{re.escape(b)}\b", low)]
    subtypes = [st for st in _IMPLEMENT_SUBTYPE_WORDS if st in low]
    colors = [c for c in _COLOR_WORDS if re.search(rf"\b{re.escape(c)}\b", low)]
    return brands, subtypes, colors


def _extract_relevance_anchors(
    *,
    asset_kind: str,
    brand_name: str | None = None,
    model_name: str | None = None,
    vehicle_type_name: str | None = None,
    vehicle_category_name: str | None = None,
    implement_category: str | None = None,
    implement_name: str | None = None,
) -> list[str]:
    if asset_kind == "implement":
        combined = " ".join(p for p in [implement_category, implement_name] if p).lower()
        for keys, _, _, _, synonyms in _CANONICAL_IMPLEMENT_RULES:
            if any(k in combined for k in keys):
                return synonyms
        raw_words = re.findall(r"[a-z0-9]{4,}", combined)
        return [w for w in raw_words if w not in _GENERIC_NOISE_WORDS]

    combined = " ".join(p for p in [brand_name, model_name] if p).lower()
    tokens = [w for w in re.findall(r"[a-z0-9]{3,}", combined) if w not in _GENERIC_NOISE_WORDS and not w.isdigit()]
    if tokens:
        return list(dict.fromkeys(tokens))

    fallback = " ".join(p for p in [vehicle_type_name, vehicle_category_name] if p).lower()
    return [w for w in re.findall(r"[a-z0-9]{3,}", fallback) if w not in _GENERIC_NOISE_WORDS]


_WRONG_VEHICLE_CLASS_MAP: dict[str, tuple[str, ...]] = {
    "lorry": ("bus", "best", "coach", "double decker", "olympian", "metrobus", "citybus", "passenger", "viking", "cheetah", "lynx", "panther", "sedan", "hatchback", "motorcycle", "scooter", "rickshaw", "auto"),
    "truck": ("bus", "best", "coach", "double decker", "olympian", "metrobus", "citybus", "passenger", "viking", "cheetah", "lynx", "panther", "sedan", "hatchback", "motorcycle", "scooter", "rickshaw"),
    "tipper": ("bus", "best", "coach", "double decker", "olympian", "metrobus", "citybus", "passenger", "viking", "cheetah", "sedan", "hatchback", "motorcycle", "scooter"),
    "bus": ("truck", "lorry", "tipper", "tractor", "excavator", "harvester", "bulldoz"),
    "tractor": ("bus", "best", "coach", "lorry", "tipper", "sedan", "hatchback", "suv", "motorcycle", "scooter", "rickshaw"),
    "car": ("bus", "truck", "lorry", "tipper", "tractor", "excavator", "harvester"),
    "suv": ("bus", "truck", "lorry", "tipper", "tractor", "excavator", "harvester"),
}

_STRICT_MODEL_VEHICLE_TYPES: frozenset[str] = frozenset({
    "car", "suv", "sedan", "hatchback", "van", "mpv", "bike", "motorcycle", "scooter",
})


def _has_wrong_vehicle_class(metadata_text: str, vehicle_type_name: str | None) -> bool:
    vtype_low = (vehicle_type_name or "").strip().lower()
    if not vtype_low:
        return False
    blocked: tuple[str, ...] = ()
    for key, bad_terms in _WRONG_VEHICLE_CLASS_MAP.items():
        if key in vtype_low:
            blocked = bad_terms
            break
    if not blocked:
        return False
    norm = re.sub(r"[_\-./,%+]+", " ", (metadata_text or "").lower())
    for term in blocked:
        if " " in term:
            if term in norm:
                return True
        elif re.search(rf"\b{re.escape(term)}\b", norm):
            return True
    return False


def _score_candidate(
    metadata_text: str,
    anchors: list[str],
    asset_kind: str,
    photo_mode: ImplementPhotoMode = "without_vehicle",
    detail_hint: str = "",
    vehicle_type_name: str = "",
) -> int:
    """Return relevance score (> 0 means valid match; higher is better match for brand, subtype, color & mode)."""
    low = (metadata_text or "").lower()
    if not low or any(bad in low for bad in _OFF_TOPIC_TOKENS):
        return 0
    if re.search(r"(?:^|[^0-9])19[0-5][0-9](?:[^0-9]|$)", low):
        return 0
    if not anchors or not any(anchor in low for anchor in anchors):
        return 0

    score = 10
    if asset_kind != "implement":
        if _has_wrong_vehicle_class(metadata_text, vehicle_type_name):
            return 0
        # Strongly prioritize exact model tokens (e.g., "nexon", "855", "575") over brand-only hits
        b_tokens = [w for w in re.findall(r"[a-z0-9]{3,}", detail_hint.lower()) if w not in _GENERIC_NOISE_WORDS]
        for tok in dict.fromkeys(b_tokens):
            if tok in low:
                score += 18 if any(ch.isdigit() for ch in tok) else 8
        if any(k in low for k in ("tractor", "lorry", "truck", "harvester", "jcb", "excavator", "tipper", "suv", "front view", "ecomet")):
            score += 6
        if ".png" in low:
            score += 4
        return score

    # Must look like farm machinery
    if not any(
        k in low
        for k in (
            "tractor", "farm", "agri", "soil", "plough", "plow", "cultivator", "rotavator",
            "rototiller", "rotavating", "tiller", "harrow", "trailer", "trolley", "implement",
            "loader", "seeder", "sprayer", "tyne", "tine", "indiamart", "imimg", "tradeindia",
            "shaktiman", "fieldking", "maschio", "rotary", "grubber",
        )
    ):
        return 0

    brands, subtypes, colors = _extract_detail_tokens(detail_hint)
    for b in brands:
        if re.search(rf"\b{re.escape(b)}\b", low):
            score += 18
    for st in subtypes:
        if st in low:
            score += 12
        elif any(w in low for w in st.split() if len(w) >= 4):
            score += 4
    for col in colors:
        if re.search(rf"\b{re.escape(col)}\b", low):
            score += 6
    if "spring" in (detail_hint or "").lower() and any(k in low for k in ("spring tine", "spring-tine", "spring_tine", "spring loaded", "spring cultivator")):
        score += 10

    has_product_cue = sum(1 for h in _STANDALONE_PRODUCT_HINTS if h in low)
    has_action_cue = sum(1 for a in _FIELD_ACTION_SIGNALS if a in low)

    if photo_mode == "without_vehicle":
        score += has_product_cue * 6
        if "reversible" in low and "reversible" not in " ".join(anchors):
            score -= 10
        if has_action_cue > 0 and has_product_cue == 0:
            score -= 8
        else:
            score -= has_action_cue * 2
        if score <= 0:
            return 0
    else:
        if "tractor" in low:
            score += 8
        score += has_action_cue * 5
        if "white background" in low:
            score -= 4

    return max(1, score)


def build_catalog_image_queries(
    *,
    asset_kind: str,
    brand_name: str | None = None,
    model_name: str | None = None,
    vehicle_type_name: str | None = None,
    vehicle_category_name: str | None = None,
    implement_category: str | None = None,
    implement_name: str | None = None,
    photo_mode: ImplementPhotoMode = "without_vehicle",
    detail_hint: str | None = None,
) -> list[str]:
    """Build clean image search queries preserving brand, subtype (e.g. Gear Drive) and tyne count."""

    def _clean(part: str | None) -> str:
        if not part:
            return ""
        text = re.sub(r"\s+", " ", part).strip()
        if not text or text.lower() in _GENERIC_NOISE_WORDS:
            return ""
        return re.sub(r"\b\d{7,12}\b", "", text).strip()

    brand = _clean(brand_name)
    model = _clean(model_name)
    vtype = _clean(vehicle_type_name) or _clean(vehicle_category_name)
    icat = _clean(implement_category)
    iname = _clean(implement_name)
    dhint = _clean(detail_hint)

    queries: list[str] = []
    if asset_kind == "implement":
        combined = f"{icat} {iname} {dhint}".lower()
        tyne_pref = _extract_tyne_prefix(combined)
        for keys, standalone_tpl, with_veh_tpl, _, _ in _CANONICAL_IMPLEMENT_RULES:
            if any(k in combined for k in keys):
                tpl = standalone_tpl if photo_mode == "without_vehicle" else with_veh_tpl
                queries.append(tpl.format(tyne=tyne_pref).replace("  ", " ").strip())
                break
        if iname and iname.lower() != icat.lower():
            exact_q = (
                f"{iname} agricultural"
                if photo_mode == "without_vehicle"
                else f"tractor {iname} field"
            )
            if exact_q.lower() not in [q.lower() for q in queries]:
                queries.append(exact_q)
        if icat:
            alt = (
                f"agricultural {icat} implement white background"
                if photo_mode == "without_vehicle"
                else f"tractor with {icat} in field"
            )
            if alt.lower() not in [q.lower() for q in queries]:
                queries.append(alt)
    else:
        if brand and model:
            combo = f"{brand} {model}" if brand.lower() not in model.lower() else model
            queries.append(f"{combo} {vtype}" if vtype and vtype.lower() not in combo.lower() else combo)
        if brand and vtype and f"{brand} {vtype}".lower() not in [q.lower() for q in queries]:
            queries.append(f"{brand} {vtype}")
        if model and vtype and len(model) >= 3:
            q_mv = f"{model} {vtype}" if vtype.lower() not in model.lower() else model
            if q_mv.lower() not in [q.lower() for q in queries]:
                queries.append(q_mv)
        if vtype and not queries:
            queries.append(f"{vtype} vehicle")

    deduped: list[str] = []
    seen: set[str] = set()
    for q in queries:
        norm = re.sub(r"\s+", " ", q).strip()
        if len(norm) >= 3 and norm.lower() not in seen:
            seen.add(norm.lower())
            deduped.append(norm[:110])
    return deduped[:3]


def _build_open_api_queries(
    *,
    asset_kind: str,
    brand_name: str | None = None,
    model_name: str | None = None,
    vehicle_type_name: str | None = None,
    implement_category: str | None = None,
    implement_name: str | None = None,
) -> list[str]:
    """Short, high-recall queries tuned specifically for Openverse & Wikimedia Commons."""
    if asset_kind == "implement":
        combined = f"{implement_category or ''} {implement_name or ''}".lower()
        for keys, _, _, open_qs, _ in _CANONICAL_IMPLEMENT_RULES:
            if any(k in combined for k in keys):
                return open_qs[:3]
        cleaned = (implement_category or implement_name or "").strip()
        return [cleaned] if cleaned else []

    out: list[str] = []
    brand = (brand_name or "").strip()
    model = (model_name or "").strip()
    vtype = (vehicle_type_name or "").strip()
    if brand and model:
        combo = model if brand.lower() in model.lower() else f"{brand} {model}"
        out.append(combo)
    if brand and vtype:
        out.append(f"{brand} {vtype}")
    elif vtype and not out:
        out.append(vtype)
    return list(dict.fromkeys(out))[:3]


def _strip_wikimedia_utm(url: str) -> str:
    if not url or "utm_" not in url:
        return url
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host in _PROXY_ALLOWED_HOSTS:
        return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    return url


def _canonical_image_key(url: str) -> str:
    """Normalize Wikimedia thumb/original variants & strip tracking query params for true deduplication."""
    clean = _strip_wikimedia_utm(url).strip()
    parsed = urlparse(clean)
    host = (parsed.hostname or "").lower()
    if host in _PROXY_ALLOWED_HOSTS:
        path = parsed.path
        m_thumb = re.search(r"/thumb/[^/]+/[^/]+/([^/]+)/\d+px-", path)
        if m_thumb:
            return f"wm:{m_thumb.group(1).lower()}"
        fname = path.rsplit("/", 1)[-1]
        if fname:
            return f"wm:{fname.lower()}"
    return f"{host}{parsed.path}".lower()


def _extract_model_core_tokens(model_name: str | None) -> list[str]:
    if not model_name:
        return []
    return [
        w for w in re.findall(r"[a-z0-9]{3,}", model_name.lower())
        if w not in _GENERIC_NOISE_WORDS
    ]


def _resolve_wikimedia_prefix_queries(
    *,
    asset_kind: str,
    brand_name: str | None = None,
    model_name: str | None = None,
    implement_category: str | None = None,
    implement_name: str | None = None,
) -> list[str]:
    """Zero-CirrusSearch prefixsearch titles for instant, overload-proof Wikimedia results."""
    if asset_kind == "implement":
        combined = f"{implement_category or ''} {implement_name or ''}".lower()
        if any(k in combined for k in ("rotavator", "rotator", "rotary tiller", "rototiller")):
            return ["File:Shaktiman", "File:Rotary tiller", "File:Rotavator"]
        if any(k in combined for k in ("spring", "kalappai", "kalapai", "cultivator", "tyne", "tine")):
            return ["File:Spring tine", "File:Field cultivator"]
        if "harrow" in combined:
            return ["File:Disc harrow", "File:Disk harrow"]
        if any(k in combined for k in ("plough", "plow")):
            return ["File:Disc plough", "File:Tractor plough"]
        if any(k in combined for k in ("trailer", "trolley")):
            return ["File:Agricultural tipper", "File:Tipper trailer"]
        if any(k in combined for k in ("seeder", "seed drill", "planter")):
            return ["File:Seed drill"]
        if "sprayer" in combined:
            return ["File:Boom sprayer"]
        return []

    out: list[str] = []
    brand = (brand_name or "").strip()
    model = (model_name or "").strip()
    if brand and model:
        combo = model if brand.lower() in model.lower() else f"{brand} {model}"
        out.append(f"File:{combo}")
        # Strip trailing edition tokens like "EV", "DI", "FE", "BS6" to also match base page images
        base_model = re.sub(r"\s+(?:ev|di|fe|bs6|bs4|plus|max|pro)$", "", model, flags=re.IGNORECASE).strip()
        if base_model and base_model.lower() != model.lower():
            base_combo = base_model if brand.lower() in base_model.lower() else f"{brand} {base_model}"
            out.append(f"File:{base_combo}")
    elif brand:
        out.append(f"File:{brand}")
    return list(dict.fromkeys(out))[:2]


def _resolve_wikimedia_categories(
    *,
    asset_kind: str,
    brand_name: str | None = None,
    model_name: str | None = None,
    vehicle_type_name: str | None = None,
    implement_category: str | None = None,
    implement_name: str | None = None,
) -> list[str]:
    """Map known machinery/tractor brands & dynamic model categories to Wikimedia Commons (zero CirrusSearch errors)."""
    if asset_kind == "implement":
        combined = f"{implement_category or ''} {implement_name or ''}".lower()
        for keys, cats in _IMPLEMENT_WIKIMEDIA_CATEGORIES:
            if any(k in combined for k in keys):
                return cats[:2]
        return []

    cats: list[str] = []
    brand = (brand_name or "").strip()
    model = (model_name or "").strip()
    brand_low = brand.lower()
    vtype_low = (vehicle_type_name or "").lower()

    if brand and model:
        base_model = re.sub(r"\s+(?:ev|di|fe|bs6|bs4|plus|max|pro)$", "", model, flags=re.IGNORECASE).strip()
        if base_model:
            cats.append(f"Category:{brand} {base_model}" if brand_low not in base_model.lower() else f"Category:{base_model}")

    if vtype_low in {"lorry", "truck", "tipper"} and brand:
        cats.append(f"Category:{brand} trucks")
    elif not vtype_low or "tractor" in vtype_low:
        for key, cat in _VEHICLE_BRAND_WIKIMEDIA_CATEGORIES.items():
            if key in brand_low:
                cats.append(cat)
    return list(dict.fromkeys(cats))[:2]


async def _fetch_wikimedia_prefix_images(
    client: httpx.AsyncClient,
    prefix: str,
    anchors: list[str],
    asset_kind: str,
    photo_mode: ImplementPhotoMode,
    detail_hint: str = "",
    vehicle_type_name: str = "",
) -> list[tuple[int, str]]:
    """Use Commons prefixsearch (no CirrusSearch overload) to resolve real raster file URLs."""
    try:
        resp = await client.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "prefixsearch",
                "gpsnamespace": 6,
                "gpssearch": prefix,
                "gpslimit": 12,
                "prop": "imageinfo",
                "iiprop": "url|mime|size",
                "iiurlwidth": 960,
                "format": "json",
            },
        )
        if resp.status_code != 200:
            return []
        pages = ((resp.json() or {}).get("query") or {}).get("pages") or {}
        scored: list[tuple[int, str]] = []
        for page in pages.values():
            title = str(page.get("title") or "")
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            mime = str(info.get("mime") or "").lower()
            if mime not in {"image/jpeg", "image/png", "image/webp"}:
                continue
            if int(info.get("width") or 0) < 320 or int(info.get("height") or 0) < 220:
                continue
            candidate = _strip_wikimedia_utm(str(info.get("thumburl") or info.get("url") or ""))
            if not is_clean_catalog_image_url(candidate):
                continue
            sc = _score_candidate(f"{title} {candidate}", anchors, asset_kind, photo_mode, detail_hint, vehicle_type_name)
            if sc > 0:
                scored.append((sc + 10, candidate))
        return scored
    except Exception:
        return []


async def _fetch_wikipedia_exact_images(
    client: httpx.AsyncClient,
    page_title: str,
    anchors: list[str],
    asset_kind: str,
    photo_mode: ImplementPhotoMode,
    detail_hint: str = "",
    vehicle_type_name: str = "",
) -> list[tuple[int, str]]:
    """Fetch embedded raster images from the exact English Wikipedia article (zero CirrusSearch)."""
    try:
        resp = await client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "titles": page_title,
                "redirects": 1,
                "prop": "images",
                "imlimit": 10,
                "format": "json",
            },
        )
        if resp.status_code != 200:
            return []
        pages = ((resp.json() or {}).get("query") or {}).get("pages") or {}
        file_titles: list[str] = []
        for page in pages.values():
            if "missing" in page:
                continue
            for img in page.get("images") or []:
                t = str(img.get("title") or "")
                low_t = t.lower()
                if not low_t.endswith((".jpg", ".jpeg", ".png", ".webp")):
                    continue
                if any(bad in low_t for bad in ("logo", "icon", "commons-", "ambox", "edit-clear", "question", "flag")):
                    continue
                if _score_candidate(t, anchors, asset_kind, photo_mode, detail_hint, vehicle_type_name) > 0:
                    file_titles.append(t)
        if not file_titles:
            return []

        info_resp = await client.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "titles": "|".join(dict.fromkeys(file_titles[:8])),
                "prop": "imageinfo",
                "iiprop": "url|mime|size",
                "iiurlwidth": 960,
                "format": "json",
            },
        )
        if info_resp.status_code != 200:
            return []
        c_pages = ((info_resp.json() or {}).get("query") or {}).get("pages") or {}
        scored: list[tuple[int, str]] = []
        for page in c_pages.values():
            title = str(page.get("title") or "")
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            mime = str(info.get("mime") or "").lower()
            if mime not in {"image/jpeg", "image/png", "image/webp"}:
                continue
            if int(info.get("width") or 0) < 320 or int(info.get("height") or 0) < 220:
                continue
            candidate = _strip_wikimedia_utm(str(info.get("thumburl") or info.get("url") or ""))
            if not is_clean_catalog_image_url(candidate):
                continue
            sc = _score_candidate(f"{title} {candidate}", anchors, asset_kind, photo_mode, detail_hint, vehicle_type_name)
            if sc > 0:
                scored.append((sc + 14, candidate))
        return scored
    except Exception:
        return []


# --- Optional official key-gated search APIs (exact IndiaMART / manufacturer product shots) ---

async def _fetch_serper_images(
    client: httpx.AsyncClient,
    api_key: str,
    query: str,
    anchors: list[str],
    asset_kind: str,
    photo_mode: ImplementPhotoMode,
    detail_hint: str,
) -> list[tuple[int, str]]:
    try:
        resp = await client.post(
            "https://google.serper.dev/images",
            headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
            json={"q": query, "gl": "in", "num": 10},
        )
        if resp.status_code != 200:
            return []
        scored: list[tuple[int, str]] = []
        for item in (resp.json() or {}).get("images") or []:
            img_url = str(item.get("imageUrl") or "").strip()
            thumb_url = str(item.get("thumbnailUrl") or "").strip()
            chosen = img_url if is_clean_catalog_image_url(img_url) else (thumb_url if is_clean_catalog_image_url(thumb_url) else "")
            if not chosen:
                continue
            meta = f"{item.get('title') or ''} {item.get('source') or ''} {item.get('link') or ''} {img_url}"
            sc = _score_candidate(meta, anchors, asset_kind, photo_mode, detail_hint)
            if sc > 0:
                scored.append((sc + 20, chosen))
        return scored
    except Exception:
        return []


async def _fetch_brave_images(
    client: httpx.AsyncClient,
    api_key: str,
    query: str,
    anchors: list[str],
    asset_kind: str,
    photo_mode: ImplementPhotoMode,
    detail_hint: str,
) -> list[tuple[int, str]]:
    try:
        resp = await client.get(
            "https://api.search.brave.com/res/v1/images/search",
            headers={"X-Subscription-Token": api_key, "Accept": "application/json"},
            params={"q": query, "country": "IN", "count": 10, "safesearch": "strict"},
        )
        if resp.status_code != 200:
            return []
        scored: list[tuple[int, str]] = []
        for item in (resp.json() or {}).get("results") or []:
            props = item.get("properties") or {}
            thumb = (item.get("thumbnail") or {}).get("src") or ""
            img_url = str(props.get("url") or "").strip()
            chosen = img_url if is_clean_catalog_image_url(img_url) else (str(thumb) if is_clean_catalog_image_url(str(thumb)) else "")
            if not chosen:
                continue
            meta = f"{item.get('title') or ''} {item.get('source') or ''} {item.get('url') or ''} {img_url}"
            sc = _score_candidate(meta, anchors, asset_kind, photo_mode, detail_hint)
            if sc > 0:
                scored.append((sc + 18, chosen))
        return scored
    except Exception:
        return []


async def _fetch_google_cse_images(
    client: httpx.AsyncClient,
    api_key: str,
    cx: str,
    query: str,
    anchors: list[str],
    asset_kind: str,
    photo_mode: ImplementPhotoMode,
    detail_hint: str,
) -> list[tuple[int, str]]:
    try:
        resp = await client.get(
            "https://www.googleapis.com/customsearch/v1",
            params={"key": api_key, "cx": cx, "q": query, "searchType": "image", "gl": "in", "num": 10, "safe": "active"},
        )
        if resp.status_code != 200:
            return []
        scored: list[tuple[int, str]] = []
        for item in (resp.json() or {}).get("items") or []:
            img_url = str(item.get("link") or "").strip()
            if not is_clean_catalog_image_url(img_url):
                continue
            meta = f"{item.get('title') or ''} {item.get('displayLink') or ''} {img_url}"
            sc = _score_candidate(meta, anchors, asset_kind, photo_mode, detail_hint)
            if sc > 0:
                scored.append((sc + 20, img_url))
        return scored
    except Exception:
        return []


# --- Official zero-key public APIs (Openverse, Wikimedia Commons, English Wikipedia) ---

async def _fetch_openverse_images(
    client: httpx.AsyncClient,
    query: str,
    anchors: list[str],
    asset_kind: str,
    photo_mode: ImplementPhotoMode,
    detail_hint: str = "",
    vehicle_type_name: str = "",
) -> list[tuple[int, str]]:
    global _OPENVERSE_COOLDOWN_UNTIL
    if time.monotonic() < _OPENVERSE_COOLDOWN_UNTIL:
        return []
    try:
        resp = await client.get(
            "https://api.openverse.org/v1/images/",
            params={"q": query, "page_size": 15},
        )
        if resp.status_code == 429:
            _OPENVERSE_COOLDOWN_UNTIL = time.monotonic() + 90.0
            return []
        if resp.status_code != 200:
            return []
        items = (resp.json() or {}).get("results") or []
        scored: list[tuple[int, str]] = []
        for item in items:
            url = str(item.get("url") or item.get("thumbnail") or "").strip()
            if not is_clean_catalog_image_url(url):
                continue
            meta_text = f"{item.get('title') or ''} {item.get('source') or ''} {url}"
            sc = _score_candidate(meta_text, anchors, asset_kind, photo_mode, detail_hint, vehicle_type_name)
            if sc > 0:
                scored.append((sc, url))
        return scored
    except Exception:
        return []


async def _fetch_wikimedia_commons_images(
    client: httpx.AsyncClient,
    query: str,
    anchors: list[str],
    asset_kind: str,
    photo_mode: ImplementPhotoMode,
    detail_hint: str = "",
    vehicle_type_name: str = "",
) -> list[tuple[int, str]]:
    gsr_q = query if "filetype:" in query else f"{query} filetype:bitmap"
    params = {
        "action": "query",
        "generator": "search",
        "gsrnamespace": 6,
        "gsrsearch": gsr_q,
        "gsrlimit": 25,
        "prop": "imageinfo",
        "iiprop": "url|mime|size",
        "iiurlwidth": 960,
        "format": "json",
    }
    try:
        data: dict = {}
        for attempt in range(2):
            resp = await client.get("https://commons.wikimedia.org/w/api.php", params=params)
            if resp.status_code != 200:
                return []
            data = resp.json() or {}
            err_code = str(((data.get("error") or {}).get("code")) or "")
            if err_code == "cirrussearch-too-busy-error" and attempt == 0:
                await asyncio.sleep(0.45)
                continue
            break
        pages = ((data or {}).get("query") or {}).get("pages") or {}
        scored: list[tuple[int, str]] = []
        for page in pages.values():
            title = str(page.get("title") or "")
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            mime = str(info.get("mime") or "").lower()
            if mime not in {"image/jpeg", "image/png", "image/webp"}:
                continue
            if int(info.get("width") or 0) < 320 or int(info.get("height") or 0) < 220:
                continue
            candidate = str(info.get("thumburl") or info.get("url") or "")
            if not is_clean_catalog_image_url(candidate):
                continue
            sc = _score_candidate(f"{title} {candidate}", anchors, asset_kind, photo_mode, detail_hint, vehicle_type_name)
            if sc > 0:
                scored.append((sc, candidate))
        return scored
    except Exception:
        return []


async def _fetch_wikimedia_category_images(
    client: httpx.AsyncClient,
    category_title: str,
    anchors: list[str],
    asset_kind: str,
    photo_mode: ImplementPhotoMode,
    detail_hint: str = "",
    vehicle_type_name: str = "",
) -> list[tuple[int, str]]:
    """Fetch curated photos directly from a Wikimedia Commons category without CirrusSearch."""
    try:
        resp = await client.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "categorymembers",
                "gcmtitle": category_title,
                "gcmtype": "file",
                "gcmlimit": 50,
                "prop": "imageinfo",
                "iiprop": "url|mime|size",
                "iiurlwidth": 960,
                "format": "json",
            },
        )
        if resp.status_code != 200:
            return []
        pages = ((resp.json() or {}).get("query") or {}).get("pages") or {}
        scored: list[tuple[int, str]] = []
        for page in pages.values():
            title = str(page.get("title") or "")
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            mime = str(info.get("mime") or "").lower()
            if mime not in {"image/jpeg", "image/png", "image/webp"}:
                continue
            if int(info.get("width") or 0) < 320 or int(info.get("height") or 0) < 220:
                continue
            candidate = str(info.get("thumburl") or info.get("url") or "")
            if not is_clean_catalog_image_url(candidate):
                continue
            sc = _score_candidate(f"{title} {candidate}", anchors, asset_kind, photo_mode, detail_hint, vehicle_type_name)
            if sc > 0:
                scored.append((sc + 2, candidate))
        return scored
    except Exception:
        return []


async def _fetch_wikipedia_page_images(
    client: httpx.AsyncClient,
    query: str,
    anchors: list[str],
    asset_kind: str,
    photo_mode: ImplementPhotoMode,
    detail_hint: str = "",
    vehicle_type_name: str = "",
) -> list[tuple[int, str]]:
    try:
        resp = await client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": query,
                "gsrlimit": 6,
                "prop": "pageimages",
                "piprop": "thumbnail|original",
                "pithumbsize": 960,
                "format": "json",
            },
        )
        if resp.status_code != 200:
            return []
        pages = ((resp.json() or {}).get("query") or {}).get("pages") or {}
        scored: list[tuple[int, str]] = []
        for page in pages.values():
            title = str(page.get("title") or "")
            if _score_candidate(title, anchors, asset_kind, photo_mode, detail_hint, vehicle_type_name) <= 0:
                continue
            thumb = (page.get("thumbnail") or {}).get("source")
            orig = (page.get("original") or {}).get("source")
            for candidate in (thumb, orig):
                if is_clean_catalog_image_url(candidate):
                    sc = _score_candidate(f"{title} {candidate}", anchors, asset_kind, photo_mode, detail_hint, vehicle_type_name)
                    if sc > 0:
                        scored.append((sc, str(candidate)))
                        break
        return scored
    except Exception:
        return []


def _cache_get(key: str) -> list[str] | None:
    entry = _SEARCH_CACHE.get(key)
    if not entry:
        return None
    ts, vals = entry
    if time.monotonic() - ts > _CACHE_TTL_SECONDS:
        _SEARCH_CACHE.pop(key, None)
        return None
    return list(vals)


def _cache_set(key: str, vals: list[str]) -> None:
    if len(_SEARCH_CACHE) >= _CACHE_MAX_ENTRIES:
        oldest = min(_SEARCH_CACHE.items(), key=lambda kv: kv[1][0])[0]
        _SEARCH_CACHE.pop(oldest, None)
    _SEARCH_CACHE[key] = (time.monotonic(), list(vals))


async def search_catalog_images(
    *,
    asset_kind: str,
    brand_name: str | None = None,
    model_name: str | None = None,
    vehicle_type_name: str | None = None,
    vehicle_category_name: str | None = None,
    implement_category: str | None = None,
    implement_name: str | None = None,
    detail_hint: str | None = None,
    photo_mode: ImplementPhotoMode = "without_vehicle",
    limit: int = 4,
    timeout_seconds: float = 6.5,
) -> list[str]:
    """Fetch verified catalog photos from official APIs (Serper/Brave/Google CSE if configured, plus Openverse & Wikimedia)."""
    paid_queries = build_catalog_image_queries(
        asset_kind=asset_kind,
        brand_name=brand_name,
        model_name=model_name,
        vehicle_type_name=vehicle_type_name,
        vehicle_category_name=vehicle_category_name,
        implement_category=implement_category,
        implement_name=implement_name,
        photo_mode=photo_mode,
        detail_hint=detail_hint,
    )
    open_queries = _build_open_api_queries(
        asset_kind=asset_kind,
        brand_name=brand_name,
        model_name=model_name,
        vehicle_type_name=vehicle_type_name,
        implement_category=implement_category,
        implement_name=implement_name,
    )
    anchors = _extract_relevance_anchors(
        asset_kind=asset_kind,
        brand_name=brand_name,
        model_name=model_name,
        vehicle_type_name=vehicle_type_name,
        vehicle_category_name=vehicle_category_name,
        implement_category=implement_category,
        implement_name=implement_name,
    )
    if not (paid_queries or open_queries) or not anchors:
        return []

    combined_detail = " ".join(p for p in [implement_category, implement_name, detail_hint, brand_name, model_name] if p)
    cache_key = f"{asset_kind}|{photo_mode}|{combined_detail.lower().strip()}|{limit}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return [maybe_wrap_catalog_image_url(u) for u in cached]

    serper_key = os.getenv("SERPER_API_KEY", "").strip()
    brave_key = os.getenv("BRAVE_SEARCH_API_KEY", "").strip()
    google_key = os.getenv("GOOGLE_CSE_API_KEY", "").strip()
    google_cx = os.getenv("GOOGLE_CSE_CX", "").strip()

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=3.0),
            follow_redirects=True,
            headers=_DEFAULT_HEADERS,
        ) as client:
            tasks = []

            # 1. Exact product search via official key-gated APIs (when configured)
            if paid_queries:
                best_paid_q = paid_queries[1] if (asset_kind == "implement" and len(paid_queries) > 1 and (implement_name or "").strip()) else paid_queries[0]
                if serper_key:
                    tasks.append(_fetch_serper_images(client, serper_key, best_paid_q, anchors, asset_kind, photo_mode, combined_detail))
                if brave_key:
                    tasks.append(_fetch_brave_images(client, brave_key, best_paid_q, anchors, asset_kind, photo_mode, combined_detail))
                if google_key and google_cx:
                    tasks.append(_fetch_google_cse_images(client, google_key, google_cx, best_paid_q, anchors, asset_kind, photo_mode, combined_detail))

            # 2. Always-available official zero-key APIs (Openverse + zero-overload Wikimedia prefix/category/exact-wiki + Search)
            vtype_str = (vehicle_type_name or "").strip()
            primary_open = open_queries[0] if open_queries else (paid_queries[0] if paid_queries else "")
            if primary_open:
                tasks.append(_fetch_openverse_images(client, primary_open, anchors, asset_kind, photo_mode, combined_detail, vtype_str))
                tasks.append(_fetch_wikimedia_commons_images(client, primary_open, anchors, asset_kind, photo_mode, combined_detail, vtype_str))
                tasks.append(_fetch_wikipedia_page_images(client, primary_open, anchors, asset_kind, photo_mode, combined_detail, vtype_str))

            if asset_kind != "implement" and brand_name and model_name:
                wiki_title = model_name.strip() if brand_name.lower() in model_name.lower() else f"{brand_name.strip()} {model_name.strip()}"
                tasks.append(_fetch_wikipedia_exact_images(client, wiki_title, anchors, asset_kind, photo_mode, combined_detail, vtype_str))

            for pref in _resolve_wikimedia_prefix_queries(
                asset_kind=asset_kind,
                brand_name=brand_name,
                model_name=model_name,
                implement_category=implement_category,
                implement_name=implement_name,
            ):
                tasks.append(_fetch_wikimedia_prefix_images(client, pref, anchors, asset_kind, photo_mode, combined_detail, vtype_str))

            wm_categories = _resolve_wikimedia_categories(
                asset_kind=asset_kind,
                brand_name=brand_name,
                model_name=model_name,
                vehicle_type_name=vehicle_type_name,
                implement_category=implement_category,
                implement_name=implement_name,
            )
            for cat in wm_categories:
                tasks.append(_fetch_wikimedia_category_images(client, cat, anchors, asset_kind, photo_mode, combined_detail, vtype_str))

            results = await asyncio.gather(*tasks, return_exceptions=True)

            all_scored: list[tuple[int, str]] = []
            for bucket in results:
                if isinstance(bucket, list):
                    all_scored.extend((sc, _strip_wikimedia_utm(u)) for sc, u in bucket)

            # Secondary Wikimedia title/synonym pass when fewer than limit unique candidates matched
            uniq_count = len({_canonical_image_key(u) for _, u in all_scored})
            if uniq_count < limit:
                extra_wm_queries = list(open_queries[1:3])
                if asset_kind == "implement" and any(k in combined_detail.lower() for k in ("rotavator", "rotator", "rotary tiller")):
                    extra_wm_queries.insert(0, "intitle:rotavator")
                if extra_wm_queries:
                    extra_tasks = [
                        _fetch_wikimedia_commons_images(client, oq, anchors, asset_kind, photo_mode, combined_detail, vtype_str)
                        for oq in dict.fromkeys(extra_wm_queries)
                    ]
                    extra_res = await asyncio.gather(*extra_tasks, return_exceptions=True)
                    for b in extra_res:
                        if isinstance(b, list):
                            all_scored.extend((sc, _strip_wikimedia_utm(u)) for sc, u in b)

            # Two-tier vehicle model matching:
            # - Exact model matches always rank first.
            # - For passenger vehicles (car/suv/bike/etc.), keep strict model-only matches when any exist.
            # - For farm/commercial machinery (tractor/lorry/truck/etc.), fill remaining slots with same-brand siblings.
            model_tokens = _extract_model_core_tokens(model_name) if asset_kind != "implement" else []
            vtype_low = vtype_str.lower()
            is_strict_model_type = any(st in vtype_low for st in _STRICT_MODEL_VEHICLE_TYPES)
            if model_tokens:
                model_matched = [pair for pair in all_scored if any(mt in pair[1].lower() for mt in model_tokens)]
                if model_matched:
                    if is_strict_model_type:
                        all_scored = model_matched
                    else:
                        model_set = {_canonical_image_key(u) for _, u in model_matched}
                        all_scored = [
                            (sc + 1000 if _canonical_image_key(u) in model_set else sc, u)
                            for sc, u in all_scored
                        ]

            all_scored.sort(key=lambda pair: pair[0], reverse=True)
            ordered: list[str] = []
            seen_keys: set[str] = set()
            for _, raw_url in all_scored:
                clean_url = _strip_wikimedia_utm(raw_url)
                ckey = _canonical_image_key(clean_url)
                if ckey not in seen_keys and is_clean_catalog_image_url(clean_url):
                    seen_keys.add(ckey)
                    ordered.append(clean_url)
                    if len(ordered) >= max(1, limit):
                        break

            if ordered:
                _cache_set(cache_key, ordered)
            return [maybe_wrap_catalog_image_url(u) for u in ordered]
    except Exception:
        return []
