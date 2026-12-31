from __future__ import annotations

import asyncio
import html
import ipaddress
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

_GENERIC_NOISE_WORDS: frozenset[str] = frozenset({
    "unknown",
    "other",
    "general",
    "n/a",
    "na",
    "none",
    "auto",
})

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

    # Check common path patterns where raster photos live cleanly
    path_lower = parsed.path.lower()
    has_raster_ext = any(ext in path_lower for ext in (".jpg", ".jpeg", ".png", ".webp"))
    is_trusted_thumb = "upload.wikimedia.org/wikipedia/" in lower_full and not path_lower.endswith(".svg")
    return has_raster_ext or is_trusted_thumb or ("format=" in parsed.query.lower() and "svg" not in lower_full)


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
        # Strip phone numbers or parenthetical hints cleanly
        text = re.sub(r"\b\d{7,12}\b", "", text).strip()
        return text

    brand = _clean(brand_name)
    model = _clean(model_name)
    vtype = _clean(vehicle_type_name) or _clean(vehicle_category_name)
    icat = _clean(implement_category)
    iname = _clean(implement_name)

    queries: list[str] = []
    if asset_kind == "implement":
        if iname and icat and icat.lower() not in iname.lower():
            queries.append(f"{iname} {icat}")
        elif iname:
            queries.append(f"{iname} tractor implement" if "implement" not in iname.lower() else iname)
        elif brand and icat:
            queries.append(f"{brand} {icat} implement")
        if icat:
            queries.append(f"{icat} tractor implement" if "tractor" not in icat.lower() else icat)
    else:
        if brand and model:
            combo = f"{brand} {model}" if brand.lower() not in model.lower() else model
            if vtype and vtype.lower() not in combo.lower():
                queries.append(f"{combo} {vtype}")
            else:
                queries.append(combo)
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
        norm = q.strip()
        if len(norm) >= 3 and norm.lower() not in seen:
            seen.add(norm.lower())
            deduped.append(norm[:100])
    return deduped[:2]


async def _fetch_bing_images(client: httpx.AsyncClient, query: str) -> list[str]:
    try:
        resp = await client.get(
            "https://www.bing.com/images/async",
            params={
                "q": query,
                "first": 1,
                "count": 10,
                "adlt": "strict",
                "qft": "+filterui:photo-photo+filterui:imagesize-large",
            },
        )
        if resp.status_code != 200 or not resp.text:
            return []
        raw_urls = re.findall(r'murl(?:&quot;|")?\s*:\s*(?:&quot;|")(https://[^"&\\]+)', resp.text)
        return [html.unescape(u) for u in raw_urls if is_clean_catalog_image_url(u)]
    except Exception:
        return []


async def _fetch_wikimedia_commons_images(client: httpx.AsyncClient, query: str) -> list[str]:
    try:
        resp = await client.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrnamespace": 6,
                "gsrsearch": query,
                "gsrlimit": 6,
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
            candidate = info.get("thumburl") or info.get("url")
            if is_clean_catalog_image_url(candidate):
                urls.append(str(candidate))
        return urls
    except Exception:
        return []


async def _fetch_wikipedia_page_images(client: httpx.AsyncClient, query: str) -> list[str]:
    try:
        resp = await client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": query,
                "gsrlimit": 4,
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
            thumb = (page.get("thumbnail") or {}).get("source")
            orig = (page.get("original") or {}).get("source")
            for candidate in (thumb, orig):
                if is_clean_catalog_image_url(candidate):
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
    """Fetch clean internet catalog/brand photos for the resolved fleet asset or implement."""
    queries = build_catalog_image_queries(
        asset_kind=asset_kind,
        brand_name=brand_name,
        model_name=model_name,
        vehicle_type_name=vehicle_type_name,
        vehicle_category_name=vehicle_category_name,
        implement_category=implement_category,
        implement_name=implement_name,
    )
    if not queries:
        return []

    primary_query = queries[0]
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=1.5),
            follow_redirects=True,
            headers=_DEFAULT_HEADERS,
        ) as client:
            tasks = [
                _fetch_bing_images(client, primary_query),
                _fetch_wikipedia_page_images(client, primary_query),
                _fetch_wikimedia_commons_images(client, primary_query),
            ]
            if len(queries) > 1:
                tasks.append(_fetch_bing_images(client, queries[1]))

            results = await asyncio.gather(*tasks, return_exceptions=True)

            ordered: list[str] = []
            seen: set[str] = set()
            # Balance clean Bing manufacturer/dealer shots with Wikimedia/Wikipedia official photos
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
