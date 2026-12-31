from __future__ import annotations

import asyncio
import html
import ipaddress
import json
import re
from urllib.parse import urlparse

import httpx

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
    "sv",
    "v2",
    "ac",
    "4wd",
    "2wd",
})

_CANONICAL_IMPLEMENT_SYNONYMS: dict[str, tuple[str, list[str]]] = {
    "rotavator": ("tractor rotavator rotary tiller", ["rotavator", "rotary tiller", "rototiller", "tiller"]),
    "rotator": ("tractor rotavator rotary tiller", ["rotavator", "rotary tiller", "rototiller", "tiller"]),
    "cultivator": ("tractor spring cultivator implement", ["cultivator", "tiller", "kalappai", "plough", "plow"]),
    "kalappai": ("tractor cultivator plough implement", ["cultivator", "plough", "plow", "kalappai", "tiller"]),
    "kalapai": ("tractor cultivator plough implement", ["cultivator", "plough", "plow", "kalappai", "tiller"]),
    "plough": ("tractor plough implement", ["plough", "plow", "cultivator", "harrow"]),
    "plow": ("tractor plough implement", ["plough", "plow", "cultivator", "harrow"]),
    "harrow": ("tractor disc harrow implement", ["harrow", "plough", "disc"]),
    "trailer": ("tractor hydraulic trailer trolley", ["trailer", "trolley", "tipper", "wagon"]),
    "leveller": ("tractor land leveller implement", ["leveller", "leveler", "grader", "scraper"]),
    "loader": ("front end loader tractor attachment", ["loader", "bucket", "backhoe"]),
    "seeder": ("tractor seed drill planter", ["seeder", "seed drill", "planter"]),
    "sprayer": ("tractor boom sprayer agricultural", ["sprayer"]),
}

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
    is_trusted_thumb = "upload.wikimedia.org/wikipedia/" in lower_full and not path_lower.endswith(".svg")
    return has_raster_ext or is_trusted_thumb or ("format=" in parsed.query.lower() and "svg" not in lower_full)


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
    """Return strong, non-generic anchor tokens that MUST appear in candidate title/URL/description."""
    if asset_kind == "implement":
        combined = " ".join(p for p in [implement_category, implement_name] if p).lower()
        for key, (_, synonyms) in _CANONICAL_IMPLEMENT_SYNONYMS.items():
            if key in combined:
                return synonyms
        raw_words = re.findall(r"[a-z0-9]{4,}", combined)
        return [w for w in raw_words if w not in _GENERIC_NOISE_WORDS]

    combined = " ".join(p for p in [brand_name, model_name] if p).lower()
    tokens = [w for w in re.findall(r"[a-z0-9]{3,}", combined) if w not in _GENERIC_NOISE_WORDS and not w.isdigit()]
    if tokens:
        return list(dict.fromkeys(tokens))

    fallback = " ".join(p for p in [vehicle_type_name, vehicle_category_name] if p).lower()
    return [w for w in re.findall(r"[a-z0-9]{3,}", fallback) if w not in _GENERIC_NOISE_WORDS]


def _is_relevant_candidate(metadata_text: str, anchors: list[str], asset_kind: str) -> bool:
    low = (metadata_text or "").lower()
    if not low or any(bad in low for bad in _OFF_TOPIC_TOKENS):
        return False
    if not anchors:
        return False
    if not any(anchor in low for anchor in anchors):
        return False
    # For implements, strongly prefer photos that aren't unrelated cars/houses/flowers
    if asset_kind == "implement" and not any(
        k in low for k in ("tractor", "farm", "agri", "soil", "plough", "plow", "cultivator", "rotavator", "tiller", "harrow", "trailer", "implement", "loader", "seeder", "sprayer")
    ):
        return False
    return True


def build_catalog_image_queries(
    *,
    asset_kind: str,
    brand_name: str | None = None,
    model_name: str | None = None,
    vehicle_type_name: str | None = None,
    vehicle_category_name: str | None = None,
    implement_category: str | None = None,
    implement_name: str | None = None,
) -> list[str]:
    """Build clean internet image search queries using brand/model/type without exposing plate numbers."""

    def _clean(part: str | None) -> str:
        if not part:
            return ""
        text = re.sub(r"\s+", " ", part).strip()
        if not text or text.lower() in _GENERIC_NOISE_WORDS:
            return ""
        text = re.sub(r"\b\d{7,12}\b", "", text).strip()
        return text

    brand = _clean(brand_name)
    model = _clean(model_name)
    vtype = _clean(vehicle_type_name) or _clean(vehicle_category_name)
    icat = _clean(implement_category)
    iname = _clean(implement_name)

    queries: list[str] = []
    if asset_kind == "implement":
        combined = f"{icat} {iname}".lower()
        for key, (canonical_query, _) in _CANONICAL_IMPLEMENT_SYNONYMS.items():
            if key in combined:
                queries.append(canonical_query)
                break
        if icat:
            fallback = f"agricultural {icat} tractor attachment"
            if fallback.lower() not in [q.lower() for q in queries]:
                queries.append(fallback)
        elif iname:
            cleaned_name = re.sub(r"\b(?:sv|sri\s+vela|engineering|works)\b", "", iname, flags=re.IGNORECASE).strip()
            if cleaned_name:
                queries.append(f"tractor {cleaned_name} implement")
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
            deduped.append(norm[:100])
    return deduped[:2]


async def _fetch_bing_images(
    client: httpx.AsyncClient,
    query: str,
    anchors: list[str],
    asset_kind: str,
) -> list[str]:
    try:
        resp = await client.get(
            "https://www.bing.com/images/async",
            params={
                "q": query,
                "first": 1,
                "count": 12,
                "adlt": "strict",
                "qft": "+filterui:photo-photo+filterui:imagesize-large",
            },
        )
        if resp.status_code != 200 or not resp.text:
            return []
        matches: list[str] = []
        for raw_m in re.findall(r'\bm="(\{[^"]+\})"', resp.text):
            try:
                obj = json.loads(html.unescape(raw_m))
            except json.JSONDecodeError:
                continue
            murl = str(obj.get("murl") or "").strip()
            if not is_clean_catalog_image_url(murl):
                continue
            meta_text = f"{obj.get('t') or ''} {obj.get('desc') or ''} {obj.get('purl') or ''} {murl}"
            if _is_relevant_candidate(meta_text, anchors, asset_kind):
                matches.append(murl)
        return matches
    except Exception:
        return []


async def _fetch_wikimedia_commons_images(
    client: httpx.AsyncClient,
    query: str,
    anchors: list[str],
    asset_kind: str,
) -> list[str]:
    try:
        resp = await client.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrnamespace": 6,
                "gsrsearch": query,
                "gsrlimit": 8,
                "prop": "imageinfo",
                "iiprop": "url|mime|size",
                "iiurlwidth": 960,
                "format": "json",
            },
        )
        if resp.status_code != 200:
            return []
        pages = ((resp.json() or {}).get("query") or {}).get("pages") or {}
        urls: list[str] = []
        for page in pages.values():
            title = str(page.get("title") or "")
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            mime = str(info.get("mime") or "").lower()
            if mime not in {"image/jpeg", "image/png", "image/webp"}:
                continue
            width = int(info.get("width") or 0)
            height = int(info.get("height") or 0)
            if width < 380 or height < 240:
                continue
            candidate = str(info.get("thumburl") or info.get("url") or "")
            if not is_clean_catalog_image_url(candidate):
                continue
            if _is_relevant_candidate(f"{title} {candidate}", anchors, asset_kind):
                urls.append(candidate)
        return urls
    except Exception:
        return []


async def _fetch_wikipedia_page_images(
    client: httpx.AsyncClient,
    query: str,
    anchors: list[str],
    asset_kind: str,
) -> list[str]:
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
        urls: list[str] = []
        for page in pages.values():
            title = str(page.get("title") or "")
            if not _is_relevant_candidate(title, anchors, asset_kind):
                continue
            thumb = (page.get("thumbnail") or {}).get("source")
            orig = (page.get("original") or {}).get("source")
            for candidate in (thumb, orig):
                if is_clean_catalog_image_url(candidate) and _is_relevant_candidate(f"{title} {candidate}", anchors, asset_kind):
                    urls.append(str(candidate))
                    break
        return urls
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
    limit: int = 4,
    timeout_seconds: float = 3.5,
) -> list[str]:
    """Fetch strictly relevance-verified internet catalog/brand photos for the resolved fleet asset or implement."""
    queries = build_catalog_image_queries(
        asset_kind=asset_kind,
        brand_name=brand_name,
        model_name=model_name,
        vehicle_type_name=vehicle_type_name,
        vehicle_category_name=vehicle_category_name,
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
    if not queries or not anchors:
        return []

    primary_query = queries[0]
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=1.5),
            follow_redirects=True,
            headers=_DEFAULT_HEADERS,
        ) as client:
            tasks = [
                _fetch_bing_images(client, primary_query, anchors, asset_kind),
                _fetch_wikipedia_page_images(client, primary_query, anchors, asset_kind),
                _fetch_wikimedia_commons_images(client, primary_query, anchors, asset_kind),
            ]
            if len(queries) > 1:
                tasks.append(_fetch_bing_images(client, queries[1], anchors, asset_kind))

            results = await asyncio.gather(*tasks, return_exceptions=True)

            ordered: list[str] = []
            seen: set[str] = set()
            for bucket in results:
                if not isinstance(bucket, list):
                    continue
                for url in bucket:
                    if url not in seen and is_clean_catalog_image_url(url):
                        seen.add(url)
                        ordered.append(url)
                        if len(ordered) >= max(1, limit):
                            return ordered
            return ordered[: max(1, limit)]
    except Exception:
        return []
