from __future__ import annotations

import asyncio
import html
import ipaddress
import json
import re
from typing import Literal
from urllib.parse import urlparse

import httpx

ImplementPhotoMode = Literal["without_vehicle", "with_vehicle"]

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
    "unsplash.com",
    "pexels.com",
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
    "garden",
    "blossom",
    "bouquet",
    "daffodil",
    "flora",
    "petal",
    "wallpaper",
    "spring_season",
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
    "gear",
    "drive",
    "tyne",
    "tine",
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

# High-value implement brand & subtype keywords that sharpen exact product matches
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
    "l blade",
    "c blade",
    "j blade",
    "tipping",
    "non tipping",
    "laser",
    "rotary",
    "gyro",
    "disc",
)

_IMPLEMENT_BRAND_TOKENS: frozenset[str] = frozenset({
    "sv", "sri vela", "shaktiman", "fieldking", "maschio", "gaspardo", "garud",
    "lemken", "landforce", "dasmesh", "sonalika", "mahindra", "swaraj", "kubota",
    "john deere", "deere", "captain", "ks", "jagatjit", "swan", "paramount",
    "beroni", "bull", "agro", "bullagro", "khedut", "eagle", "kartar", "new holland",
    "massey", "vst", "tafe", "eicher", "escorts", "force", "solis",
})

_COLOR_WORDS: frozenset[str] = frozenset({
    "green", "red", "blue", "yellow", "orange", "white", "black", "grey", "gray", "silver",
})

# Trusted farm-equipment product catalog hosts that typically provide clean white/solid-background shots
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
    "white background",
    "isolated",
    "product",
    "catalog",
    "price",
    "rigid",
    "duck foot",
    "duck-foot",
    "gear drive",
    "tyne",
    "tine",
)

_FIELD_ACTION_SIGNALS: tuple[str, ...] = (
    "in field",
    "in the field",
    "working in",
    "pulling",
    "ploughing",
    "plowing",
    "puddling",
    "john deere tractor",
    "new holland tractor",
    "massey ferguson",
    "driver",
    "farmer",
    "farming in",
    "operating",
    "video",
    "demo",
    "action",
)

_CANONICAL_IMPLEMENT_RULES: list[tuple[tuple[str, ...], str, str, list[str]]] = [
    (
        ("spring",),
        "{tyne}tyne spring loaded cultivator white background product",
        "tractor pulling {tyne}tyne spring cultivator in field",
        ["cultivator", "spring", "tiller", "tyne", "tine"],
    ),
    (
        ("rotavator", "rotator", "rotary tiller", "rototiller"),
        "rotavator rotary tiller machine white background product",
        "tractor with rotavator working in field",
        ["rotavator", "rotary tiller", "rototiller", "tiller"],
    ),
    (
        ("duck foot", "duckfoot", "rigid", "kalappai", "kalapai", "tyne", "tine", "cultivator"),
        "{tyne}tyne rigid duck foot cultivator white background product",
        "tractor pulling {tyne}tyne cultivator in field",
        ["cultivator", "duck foot", "rigid", "tyne", "tine", "kalappai", "tiller"],
    ),
    (
        ("reversible", "mb plough", "mb plow", "moldboard"),
        "reversible hydraulic mb plough white background product",
        "tractor pulling reversible plough in field",
        ["plough", "plow", "moldboard", "reversible"],
    ),
    (
        ("disc plough", "disc plow"),
        "disc plough agricultural implement white background product",
        "tractor with disc plough in field",
        ["disc plough", "disc plow", "plough", "plow"],
    ),
    (
        ("harrow",),
        "disc harrow agricultural implement white background product",
        "tractor pulling disc harrow in field",
        ["harrow", "disc"],
    ),
    (
        ("plough", "plow"),
        "agricultural plough implement white background product",
        "tractor ploughing in field",
        ["plough", "plow", "cultivator"],
    ),
    (
        ("trailer", "trolley"),
        "hydraulic tipping trailer trolley white background product",
        "tractor pulling hydraulic trailer trolley",
        ["trailer", "trolley", "tipper", "wagon"],
    ),
    (
        ("leveller", "leveler"),
        "laser land leveller implement white background product",
        "tractor with land leveller in field",
        ["leveller", "leveler", "grader", "scraper"],
    ),
    (
        ("loader", "bucket"),
        "front end loader attachment white background product",
        "tractor with front end loader bucket",
        ["loader", "bucket"],
    ),
    (
        ("seeder", "seed drill", "planter"),
        "seed drill planter implement white background product",
        "tractor pulling seed drill planter in field",
        ["seeder", "seed drill", "planter"],
    ),
    (
        ("sprayer",),
        "agricultural boom sprayer white background product",
        "tractor with boom sprayer in field",
        ["sprayer"],
    ),
]

_DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36 TRAMS-Catalog/1.0"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def is_clean_catalog_image_url(url: str | None) -> bool:
    """Validate that a candidate URL is a public HTTPS raster photo URL without stock watermarks."""
    if not url or not isinstance(url, str):
        return False
    candidate = html.unescape(url.strip())
    if len(candidate) < 12 or len(candidate) > 500:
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
    is_trusted_thumb = (
        ("upload.wikimedia.org/wikipedia/" in lower_full and not path_lower.endswith(".svg"))
        or ("mm.bing.net/th" in lower_full and "id=" in parsed.query.lower())
        or ("imimg.com/" in lower_full)
    )
    return has_raster_ext or is_trusted_thumb or ("format=" in parsed.query.lower() and "svg" not in lower_full)


def _extract_detail_tokens(text: str) -> tuple[list[str], list[str], list[str]]:
    """Extracts (brand_tokens, subtype_phrases, color_tokens) from implement name + description."""
    low = (text or "").lower()
    brands = [b for b in _IMPLEMENT_BRAND_TOKENS if re.search(rf"\b{re.escape(b)}\b", low)]
    subtypes = [st for st in _IMPLEMENT_SUBTYPE_WORDS if st in low]
    colors = [c for c in _COLOR_WORDS if re.search(rf"\b{re.escape(c)}\b", low)]
    return brands, subtypes, colors


def _extract_tyne_prefix(text: str) -> str:
    m = re.search(r"\b(\d{1,2})\s*-?\s*(?:tyne|tine|row|furrow|disc)\b", text.lower())
    return f"{m.group(1)} " if m else ""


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
        for keys, _, _, synonyms in _CANONICAL_IMPLEMENT_RULES:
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


def _score_candidate(
    metadata_text: str,
    anchors: list[str],
    asset_kind: str,
    photo_mode: ImplementPhotoMode = "without_vehicle",
    detail_hint: str = "",
) -> int:
    """Return relevance score (> 0 means valid match; higher is better match for brand, subtype, color & mode)."""
    low = (metadata_text or "").lower()
    if not low or any(bad in low for bad in _OFF_TOPIC_TOKENS):
        return 0
    if not anchors or not any(anchor in low for anchor in anchors):
        return 0

    score = 10
    if asset_kind != "implement":
        return score

    # Must look like farm machinery
    if not any(
        k in low
        for k in (
            "tractor", "farm", "agri", "soil", "plough", "plow", "cultivator", "rotavator",
            "rototiller", "tiller", "harrow", "trailer", "trolley", "implement", "loader",
            "seeder", "sprayer", "tyne", "tine", "indiamart", "imimg", "tradeindia",
            "shaktiman", "fieldking", "maschio", "rotary",
        )
    ):
        return 0

    # Reward exact brand, subtype (e.g. "gear drive"), and color hints (e.g. "green")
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

    has_product_cue = sum(1 for h in _STANDALONE_PRODUCT_HINTS if h in low)
    has_action_cue = sum(1 for a in _FIELD_ACTION_SIGNALS if a in low)

    if photo_mode == "without_vehicle":
        score += has_product_cue * 6
        if "reversible" in low and "reversible" not in " ".join(anchors):
            score -= 10
        if has_action_cue > 0 and has_product_cue == 0:
            score -= 12
        else:
            score -= has_action_cue * 4
        if score <= 2:
            return 0
    else:
        if "tractor" in low:
            score += 8
        score += has_action_cue * 6
        if "white background" in low:
            score -= 4
        if "tractor" not in low and has_action_cue == 0:
            score -= 6

    return max(1, score) if score > 0 else 0


def _is_relevant_candidate(
    metadata_text: str,
    anchors: list[str],
    asset_kind: str,
    photo_mode: ImplementPhotoMode = "without_vehicle",
) -> bool:
    return _score_candidate(metadata_text, anchors, asset_kind, photo_mode) > 0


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
    """Build clean internet image search queries preserving brand, subtype (e.g. Gear Drive) and tyne count."""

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
        for keys, standalone_tpl, with_veh_tpl, _ in _CANONICAL_IMPLEMENT_RULES:
            if any(k in combined for k in keys):
                tpl = standalone_tpl if photo_mode == "without_vehicle" else with_veh_tpl
                queries.append(tpl.format(tyne=tyne_pref).replace("  ", " ").strip())
                break

        # High-precision brand + subtype query (e.g. "SV Gear Drive Rotavator" / "tractor SV Gear Drive Rotavator")
        if iname and iname.lower() != icat.lower():
            exact_q = (
                f"{iname} agricultural"
                if photo_mode == "without_vehicle"
                else f"tractor {iname} field"
            )
            if exact_q.lower() not in [q.lower() for q in queries]:
                queries.append(exact_q)

        brands, subtypes, colors = _extract_detail_tokens(combined)
        if icat and (brands or subtypes):
            prefix = " ".join(dict.fromkeys([*brands[:1], *subtypes[:1], *colors[:1]])).strip()
            refined = (
                f"{prefix} {icat} product"
                if photo_mode == "without_vehicle"
                else f"tractor {prefix} {icat} working"
            )
            if refined.lower() not in [q.lower() for q in queries]:
                queries.append(refined)

        if icat:
            alt = (
                f"agricultural {icat} implement white background"
                if photo_mode == "without_vehicle"
                else f"tractor with {icat} in field"
            )
            if alt.lower() not in [q.lower() for q in queries]:
                queries.append(alt)
        elif iname:
            queries.append(
                f"{iname} implement product"
                if photo_mode == "without_vehicle"
                else f"tractor with {iname} field"
            )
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


async def _fetch_bing_images(
    client: httpx.AsyncClient,
    query: str,
    anchors: list[str],
    asset_kind: str,
    photo_mode: ImplementPhotoMode,
    detail_hint: str = "",
) -> list[tuple[int, str]]:
    try:
        # Omit imagesize-large so crisp 400-600px IndiaMART/manufacturer product cutouts are included
        resp = await client.get(
            "https://www.bing.com/images/async",
            params={
                "q": query,
                "first": 1,
                "count": 20,
                "adlt": "strict",
                "qft": "+filterui:photo-photo",
            },
        )
        if resp.status_code != 200 or not resp.text:
            return []
        scored: list[tuple[int, str]] = []
        raw_blocks = re.findall(r'\bm="(\{[^"]+\})"', resp.text)
        if not raw_blocks:
            raw_blocks = re.findall(r"\bm='(\{[^']+\})'", resp.text)
        for raw_m in raw_blocks:
            try:
                obj = json.loads(html.unescape(raw_m))
            except json.JSONDecodeError:
                continue
            murl = str(obj.get("murl") or "").strip()
            turl = str(obj.get("turl") or "").strip()
            chosen = murl if is_clean_catalog_image_url(murl) else (turl if is_clean_catalog_image_url(turl) else "")
            if not chosen:
                continue
            meta_text = f"{obj.get('t') or ''} {obj.get('desc') or ''} {obj.get('purl') or ''} {murl}"
            sc = _score_candidate(meta_text, anchors, asset_kind, photo_mode, detail_hint)
            if sc > 0:
                scored.append((sc, chosen))
        return scored
    except Exception:
        return []


async def _fetch_duckduckgo_images(
    client: httpx.AsyncClient,
    query: str,
    anchors: list[str],
    asset_kind: str,
    photo_mode: ImplementPhotoMode,
    detail_hint: str = "",
) -> list[tuple[int, str]]:
    """Zero-key DuckDuckGo image search fallback when Bing blocks/throttles or returns sparse results."""
    try:
        tok_resp = await client.get("https://duckduckgo.com/", params={"q": query})
        if tok_resp.status_code != 200 or not tok_resp.text:
            return []
        m_vqd = re.search(r'vqd=["\']?([0-9\-]+)["\']?', tok_resp.text)
        if not m_vqd:
            return []
        vqd = m_vqd.group(1)
        api_resp = await client.get(
            "https://duckduckgo.com/i.js",
            params={"l": "in-en", "o": "json", "q": query, "vqd": vqd, "f": ",,,,,", "p": "1"},
            headers={**_DEFAULT_HEADERS, "Referer": "https://duckduckgo.com/"},
        )
        if api_resp.status_code != 200:
            return []
        items = (api_resp.json() or {}).get("results") or []
        scored: list[tuple[int, str]] = []
        for item in items[:20]:
            img_url = str(item.get("image") or "").strip()
            thumb_url = str(item.get("thumbnail") or "").strip()
            chosen = img_url if is_clean_catalog_image_url(img_url) else (thumb_url if is_clean_catalog_image_url(thumb_url) else "")
            if not chosen:
                continue
            meta_text = f"{item.get('title') or ''} {item.get('url') or ''} {img_url}"
            sc = _score_candidate(meta_text, anchors, asset_kind, photo_mode, detail_hint)
            if sc > 0:
                scored.append((sc, chosen))
        return scored
    except Exception:
        return []


async def _fetch_openverse_images(
    client: httpx.AsyncClient,
    query: str,
    anchors: list[str],
    asset_kind: str,
    photo_mode: ImplementPhotoMode,
    detail_hint: str = "",
) -> list[tuple[int, str]]:
    """Zero-key Openverse public image search fallback."""
    try:
        resp = await client.get(
            "https://api.openverse.org/v1/images/",
            params={"q": query, "page_size": 10},
        )
        if resp.status_code != 200:
            return []
        items = (resp.json() or {}).get("results") or []
        scored: list[tuple[int, str]] = []
        for item in items:
            url = str(item.get("url") or item.get("thumbnail") or "").strip()
            if not is_clean_catalog_image_url(url):
                continue
            meta_text = f"{item.get('title') or ''} {item.get('source') or ''} {url}"
            sc = _score_candidate(meta_text, anchors, asset_kind, photo_mode, detail_hint)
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
) -> list[tuple[int, str]]:
    try:
        resp = await client.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrnamespace": 6,
                "gsrsearch": query,
                "gsrlimit": 10,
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
            sc = _score_candidate(f"{title} {candidate}", anchors, asset_kind, photo_mode, detail_hint)
            if sc > 0:
                scored.append((sc, candidate))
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
) -> list[tuple[int, str]]:
    try:
        resp = await client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": query,
                "gsrlimit": 5,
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
            if _score_candidate(title, anchors, asset_kind, photo_mode, detail_hint) <= 0:
                continue
            thumb = (page.get("thumbnail") or {}).get("source")
            orig = (page.get("original") or {}).get("source")
            for candidate in (thumb, orig):
                if is_clean_catalog_image_url(candidate):
                    sc = _score_candidate(f"{title} {candidate}", anchors, asset_kind, photo_mode, detail_hint)
                    if sc > 0:
                        scored.append((sc, str(candidate)))
                        break
        return scored
    except Exception:
        return []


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
    timeout_seconds: float = 6.0,
) -> list[str]:
    """Fetch strictly relevance-verified catalog photos across Bing, DuckDuckGo, Wikimedia & Openverse."""
    queries = build_catalog_image_queries(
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
    anchors = _extract_relevance_anchors(
        asset_kind=asset_kind,
        brand_name=brand_name,
        model_name=model_name,
        vehicle_type_name=vehicle_type_name,
        vehicle_category_name=vehicle_category_name,
        implement_category=implement_category,
        implement_name=implement_name,
    )
    if not queries or not anchors:
        return []

    combined_detail = " ".join(p for p in [implement_category, implement_name, detail_hint, brand_name, model_name] if p)
    primary_query = queries[0]
    fallback_query = queries[1] if len(queries) > 1 else primary_query

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=3.0),
            follow_redirects=True,
            headers=_DEFAULT_HEADERS,
        ) as client:
            tasks = [
                _fetch_bing_images(client, q, anchors, asset_kind, photo_mode, combined_detail)
                for q in queries
            ]
            # Always enable Wikimedia + DuckDuckGo + Openverse fallbacks so Bing blocking never returns []
            tasks.append(_fetch_duckduckgo_images(client, fallback_query, anchors, asset_kind, photo_mode, combined_detail))
            tasks.append(_fetch_wikimedia_commons_images(client, primary_query, anchors, asset_kind, photo_mode, combined_detail))
            tasks.append(_fetch_wikipedia_page_images(client, primary_query, anchors, asset_kind, photo_mode, combined_detail))

            results = await asyncio.gather(*tasks, return_exceptions=True)

            all_scored: list[tuple[int, str]] = []
            for bucket in results:
                if isinstance(bucket, list):
                    all_scored.extend(bucket)

            # Final fallback: Openverse only if primary engines came back sparse (< limit)
            if len(all_scored) < limit:
                ov_res = await _fetch_openverse_images(client, fallback_query, anchors, asset_kind, photo_mode, combined_detail)
                all_scored.extend(ov_res)

            all_scored.sort(key=lambda pair: pair[0], reverse=True)
            ordered: list[str] = []
            seen: set[str] = set()
            for _, url in all_scored:
                if url not in seen and is_clean_catalog_image_url(url):
                    seen.add(url)
                    ordered.append(url)
                    if len(ordered) >= max(1, limit):
                        return ordered
            return ordered[: max(1, limit)]
    except Exception:
        return []
