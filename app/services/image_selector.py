"""2-stage visual quality & Vision-AI catalog image selector for TRAMS.

100% Render-safe (uses only Pillow, numpy, opencv-python-headless, httpx from requirements.txt).

Stage 1 (0 external tokens, always runs):
  - Concurrently fetches lightweight candidate image bytes with SSRF/content-type/size guards.
  - Drops dead 404/403/HTML URLs, tiny thumbnails, corrupt files, and extreme aspect banners.
  - Perceptually deduplicates visually identical or cropped copies via 64-bit dHash (Hamming <= 6).
  - Scores real pixel quality: Laplacian sharpness, exposure/contrast, aspect ratio,
    clean transparent/white studio background detection, center-vs-border clutter ratio,
    letterbox-bar detection, and dominant foreground HSV color matching.

Stage 2 (single compact Vision-AI contact-sheet call when a Vision provider is enabled):
  - Stitches up to 6 verified candidates into one numbered JPEG contact sheet (#1..#6).
  - Asks Vision AI to verify exact vehicle/model or implement/tyne/mode match, reject
    mismatches (wrong model, building, bus vs lorry, walk-behind tiller, cluttered shot,
    watermark, diagram), and choose the single best image.
  - Falls back cleanly to Stage 1 CV ranking on disabled/quota-exhausted/timeout errors.
"""
from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
import io
import ipaddress
import re
import time
from typing import Any
from urllib.parse import urlparse

import cv2
import httpx
import numpy as np
from PIL import Image, ImageDraw

from app.providers.registry import ProviderRegistry
from app.services.internet_image_search import (
    ImplementPhotoMode,
    is_clean_catalog_image_url,
    maybe_wrap_catalog_image_url,
    search_catalog_images,
)

_FETCH_HEADERS: dict[str, str] = {
    "User-Agent": "TRAMS-Fleet-Catalog/1.0 (https://trams.app)",
    "Accept": "image/webp,image/png,image/jpeg,image/*;q=0.8",
}
_MAX_FETCH_BYTES = 3 * 1024 * 1024
_MIN_WIDTH = 260
_MIN_HEIGHT = 180
_DEAD_URL_TTL_SECONDS = 6 * 3600.0
_DEAD_URL_MAX_ENTRIES = 512
_DEAD_URL_CACHE: dict[str, float] = {}


def _is_dead_url(url: str) -> bool:
    ts = _DEAD_URL_CACHE.get(url)
    if ts is None:
        return False
    if time.monotonic() - ts > _DEAD_URL_TTL_SECONDS:
        _DEAD_URL_CACHE.pop(url, None)
        return False
    return True


def _mark_dead_url(url: str) -> None:
    if len(_DEAD_URL_CACHE) >= _DEAD_URL_MAX_ENTRIES:
        oldest = min(_DEAD_URL_CACHE.items(), key=lambda kv: kv[1])[0]
        _DEAD_URL_CACHE.pop(oldest, None)
    _DEAD_URL_CACHE[url] = time.monotonic()


def _exact_variant_bonus(
    url: str,
    *,
    asset_kind: str,
    model_name: str | None,
    vehicle_type_name: str | None,
    implement_name: str | None,
) -> float:
    low_u = (url or "").lower()
    if not low_u:
        return 0.0
    bonus = 0.0
    if asset_kind != "implement":
        m_low = (model_name or "").lower()
        for tok in ("ev", "cng", "hybrid", "pickup", "pik-up", "tipper", "turbo"):
            if re.search(rf"\b{re.escape(tok)}\b", m_low) and re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", low_u):
                bonus += 14.0
        for num in re.findall(r"\b\d{2,4}\b", m_low):
            if num in low_u:
                bonus += 10.0
        if "tipper" in (vehicle_type_name or "").lower() and "tipper" in low_u:
            bonus += 8.0
    else:
        iname = (implement_name or "").lower()
        for tok in ("spring", "rotavator", "rotary", "disc", "tipper", "hydraulic", "reversible", "duck", "seed", "sprayer"):
            if re.search(rf"\b{re.escape(tok)}\b", iname) and tok in low_u:
                bonus += 6.0
    return min(22.0, bonus)

# HSV hue/saturation checks for dominant foreground color verification (OpenCV H in 0..179)
_COLOR_WORDS_ORDER: tuple[str, ...] = (
    "red", "blue", "green", "yellow", "orange", "white", "black", "grey", "gray", "silver",
)

_VISION_PICKER_PROMPT = """You are a strict fleet catalog photo quality verifier for TRAMS (Tractor Rental and Accounts Management System).
You are given a single contact sheet containing {count} numbered candidate photos (#1 to #{count}).

TARGET ASSET TO MATCH:
{target_desc}

For EACH numbered photo (#1 .. #{count}), visually inspect the ACTUAL pixels carefully:
- Is it REALLY the requested vehicle brand/model/type OR exact agricultural implement subtype/mode?
- Reject (match=false) any photo that shows:
  * A different vehicle class (e.g., bus/van instead of lorry/truck, truck instead of car, tractor instead of implement)
  * A clearly wrong model/brand when an exact model was requested
  * Walk-behind/handheld mini garden tiller when a tractor-mounted cultivator/kalappai/rotavator is requested
  * Buildings, factories, offices, logos, diagrams, charts, stamps, toys, scale models, B&W archival photos, or heavy watermarks
  * Severe blur, heavy cropping cutting off >40% of the machine, pitch-dark lighting, or huge people/crowds blocking the subject
- For `without_vehicle` implement mode: strongly prefer clean standalone studio/white-background or isolated implement shots over tractors pulling them in distant fields.
- For `with_vehicle` implement mode: prefer clear shots showing a tractor connected to/pulling the matching implement in the field.
- For vehicles: strongly prefer crisp front or 3/4 exterior catalog view (clean white/transparent background > clear outdoor photo > distant/rear-only shot).
- Prefer matching color when a color hint is given.

Return ONLY valid JSON (no markdown fences):
{{
  "best_index": integer (1..{count}, or 0 if NONE match),
  "ranked": [
    {{"index": 1, "match": true, "score": 0..100, "reason": "short <=8 words"}}
  ],
  "summary": "short 1-sentence reason for best pick"
}}"""


@dataclass
class CandidateVisualMetrics:
    raw_url: str
    image_bytes: bytes
    pil_rgb: Image.Image
    width: int
    height: int
    aspect_ratio: float
    dhash: int
    has_transparent_bg: bool
    has_white_studio_bg: bool
    sharpness: float
    exposure_score: float
    framing_score: float
    clutter_penalty: float
    letterbox_penalty: float
    color_bonus: float
    total_cv_score: float
    notes: list[str] = field(default_factory=list)


@dataclass
class ImageSelectionResult:
    urls: list[str] = field(default_factory=list)
    best_url: str | None = None
    verified_by_ai: bool = False
    selection_summary: str | None = None
    candidate_count_checked: int = 0
    candidate_count_rejected: int = 0


def extract_color_hint(text: str | None) -> str | None:
    low = (text or "").lower()
    if not low:
        return None
    for col in _COLOR_WORDS_ORDER:
        if re.search(rf"\b{re.escape(col)}\b", low):
            return "grey" if col == "gray" else col
    return None


def _is_safe_public_https(url: str) -> bool:
    if not is_clean_catalog_image_url(url):
        return False
    try:
        parsed = urlparse(url)
        if parsed.scheme.lower() != "https" or not parsed.hostname:
            return False
        host = parsed.hostname.lower().strip(".")
        if host in {"localhost", "127.0.0.1", "0.0.0.0"} or host.endswith((".local", ".internal")):
            return False
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return False
        except ValueError:
            pass
        return True
    except Exception:
        return False


def compute_dhash(img: Image.Image) -> int:
    """Compute 64-bit difference perceptual hash for visual near-duplicate detection."""
    small = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def dhash_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _color_match_score(arr_rgb: np.ndarray, color_hint: str | None) -> tuple[float, str | None]:
    if not color_hint:
        return 0.0, None
    h, w = arr_rgb.shape[:2]
    # Inspect center 60% crop (avoid sky/grass/white background)
    y0, y1 = int(h * 0.2), int(h * 0.8)
    x0, x1 = int(w * 0.2), int(w * 0.8)
    crop = arr_rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return 0.0, None

    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # Mask out bright white studio pixels when evaluating chromatic hues
    non_white = ~((sat < 30) & (val > 220))
    total = int(np.count_nonzero(non_white))
    if total < 50:
        return 0.0, None

    target = color_hint.lower()
    if target == "red":
        mask = non_white & ((hue <= 12) | (hue >= 165)) & (sat >= 65) & (val >= 50)
    elif target == "orange":
        mask = non_white & (hue >= 8) & (hue <= 26) & (sat >= 80) & (val >= 70)
    elif target == "yellow":
        mask = non_white & (hue >= 20) & (hue <= 38) & (sat >= 75) & (val >= 80)
    elif target == "green":
        mask = non_white & (hue >= 36) & (hue <= 88) & (sat >= 45) & (val >= 40)
    elif target == "blue":
        mask = non_white & (hue >= 92) & (hue <= 136) & (sat >= 50) & (val >= 40)
    elif target == "black":
        mask = non_white & (val <= 65)
    elif target == "white":
        mask = (sat < 38) & (val >= 205)
        total = crop.shape[0] * crop.shape[1]
    elif target in {"grey", "silver"}:
        mask = (sat < 42) & (val >= 75) & (val <= 205)
        total = crop.shape[0] * crop.shape[1]
    else:
        return 0.0, None

    ratio = float(np.count_nonzero(mask)) / float(max(1, total))
    if ratio >= 0.20:
        return 10.0, f"{target} match"
    if ratio >= 0.10:
        return 5.0, f"partial {target}"
    return 0.0, None


def inspect_candidate_bytes(
    raw_url: str,
    raw_bytes: bytes,
    *,
    meta_rank_bonus: float = 0.0,
    asset_kind: str = "vehicle",
    photo_mode: ImplementPhotoMode = "without_vehicle",
    color_hint: str | None = None,
) -> CandidateVisualMetrics | None:
    """Inspect real decoded image pixels for sharpness, exposure, studio bg, clutter & duplicates."""
    if not raw_bytes or len(raw_bytes) > _MAX_FETCH_BYTES:
        return None
    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            orig_mode = opened.mode
            w, h = opened.size
            if w < _MIN_WIDTH or h < _MIN_HEIGHT:
                return None
            aspect = w / float(h)
            if aspect < 0.55 or aspect > 3.1:
                return None

            has_alpha = False
            if orig_mode in {"RGBA", "LA"} or (orig_mode == "P" and "transparency" in opened.info):
                rgba = opened.convert("RGBA")
                alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
                top = alpha[: max(1, h // 10), :].ravel()
                bot = alpha[-max(1, h // 10) :, :].ravel()
                lft = alpha[:, : max(1, w // 10)].ravel()
                rgt = alpha[:, -max(1, w // 10) :].ravel()
                border_alpha = np.concatenate([top, bot, lft, rgt])
                transparent_frac = float(np.mean(border_alpha < 40))
                center_opaque = float(np.mean(alpha[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] > 180))
                has_alpha = transparent_frac >= 0.18 and center_opaque >= 0.25
                # Composite cleanly over crisp white canvas for CV + contact-sheet rendering
                white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                white_bg.alpha_composite(rgba)
                rgb_img = white_bg.convert("RGB")
            else:
                rgb_img = opened.convert("RGB")
    except Exception:
        return None

    # Downscale copy for fast consistent pixel analysis on Render CPU
    thumb = rgb_img.copy()
    thumb.thumbnail((512, 512), Image.Resampling.BILINEAR)
    arr_rgb = np.asarray(thumb, dtype=np.uint8)
    th, tw = arr_rgb.shape[:2]
    gray = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2GRAY)

    # 1. Sharpness via Laplacian variance
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap_var < 14.0:
        return None  # Severely blurry / solid blank image
    if lap_var >= 220.0:
        sharp_pts = 14.0
    elif lap_var >= 90.0:
        sharp_pts = 10.0
    elif lap_var >= 40.0:
        sharp_pts = 6.0
    else:
        sharp_pts = 1.0

    # 2. Exposure & contrast
    mean_lum = float(np.mean(gray))
    std_lum = float(np.std(gray))
    if mean_lum < 26.0 or mean_lum > 248.0 or std_lum < 18.0:
        return None  # Pitch black, blank whiteout, or flat grey
    exp_pts = 10.0
    if mean_lum < 58.0 or mean_lum > 228.0:
        exp_pts -= 4.0
    if std_lum < 32.0:
        exp_pts -= 4.0

    # 3. Framing & catalog aspect ratio
    if 1.15 <= aspect <= 1.85:
        frame_pts = 12.0
    elif 0.90 <= aspect <= 2.25:
        frame_pts = 8.0
    elif 0.72 <= aspect <= 2.55:
        frame_pts = 3.0
    else:
        frame_pts = -4.0

    # 4. White/light studio background detector (border uniform bright ring around distinct subject)
    b_y = max(2, th // 12)
    b_x = max(2, tw // 12)
    border_pixels = np.concatenate([
        gray[:b_y, :].ravel(),
        gray[-b_y:, :].ravel(),
        gray[:, :b_x].ravel(),
        gray[:, -b_x:].ravel(),
    ])
    center_crop = gray[th // 5 : (4 * th) // 5, tw // 5 : (4 * tw) // 5]
    has_white_bg = (
        not has_alpha
        and float(np.mean(border_pixels)) >= 224.0
        and float(np.std(border_pixels)) <= 24.0
        and float(np.std(center_crop)) >= 28.0
    )

    # 5. Edge clutter (border vs center subject ratio)
    edges = cv2.Canny(gray, 80, 160)
    border_edge_mask = np.ones_like(edges, dtype=bool)
    border_edge_mask[b_y * 2 : th - b_y * 2, b_x * 2 : tw - b_x * 2] = False
    center_edge_density = float(np.mean(edges[th // 5 : (4 * th) // 5, tw // 5 : (4 * tw) // 5] > 0))
    border_edge_density = float(np.mean(edges[border_edge_mask] > 0)) if np.any(border_edge_mask) else 0.0
    clutter_pen = 0.0
    if center_edge_density < 0.015:
        clutter_pen += 8.0  # Empty / low-detail subject
    if border_edge_density > 0.14 and border_edge_density > center_edge_density * 1.15:
        clutter_pen += 6.0  # Cluttered background foliage/wires/text

    # 6. Dark letterbox bar detection (screenshots / cropped YouTube frames)
    top_row = gray[: max(2, th // 14), :]
    bot_row = gray[-max(2, th // 14) :, :]
    letterbox_pen = 0.0
    if float(np.mean(top_row)) < 22.0 and float(np.std(top_row)) < 12.0 and float(np.mean(bot_row)) < 22.0 and float(np.std(bot_row)) < 12.0:
        letterbox_pen = 12.0

    # 7. Color hint match
    col_pts, col_note = _color_match_score(arr_rgb, color_hint)

    # 8. Studio / cutout bonus weighted by asset kind & implement mode
    studio_pts = 0.0
    notes: list[str] = []
    if has_alpha:
        studio_pts = 28.0 if (asset_kind != "implement" or photo_mode == "without_vehicle") else 8.0
        notes.append("transparent cutout")
    elif has_white_bg:
        studio_pts = 22.0 if (asset_kind != "implement" or photo_mode == "without_vehicle") else 6.0
        notes.append("clean white bg")
    elif asset_kind == "implement" and photo_mode == "with_vehicle":
        studio_pts = 6.0 if center_edge_density >= 0.03 else 0.0
        notes.append("field scene")

    if w >= 800 and h >= 500:
        res_pts = 6.0
    elif w >= 550:
        res_pts = 3.0
    else:
        res_pts = 0.0

    if lap_var >= 150.0:
        notes.append("sharp")
    if col_note:
        notes.append(col_note)
    if letterbox_pen > 0:
        notes.append("letterboxed")

    total = meta_rank_bonus + studio_pts + sharp_pts + exp_pts + frame_pts + res_pts + col_pts - clutter_pen - letterbox_pen

    return CandidateVisualMetrics(
        raw_url=raw_url,
        image_bytes=raw_bytes,
        pil_rgb=thumb,
        width=w,
        height=h,
        aspect_ratio=aspect,
        dhash=compute_dhash(thumb),
        has_transparent_bg=has_alpha,
        has_white_studio_bg=has_white_bg,
        sharpness=round(lap_var, 1),
        exposure_score=round(exp_pts, 1),
        framing_score=round(frame_pts, 1),
        clutter_penalty=round(clutter_pen, 1),
        letterbox_penalty=round(letterbox_pen, 1),
        color_bonus=round(col_pts, 1),
        total_cv_score=round(total, 2),
        notes=notes,
    )


def build_contact_sheet_jpeg(candidates: list[CandidateVisualMetrics]) -> str:
    """Stitch up to 6 candidates into one clean numbered JPEG contact sheet (base64)."""
    tiles = candidates[:6]
    n = len(tiles)
    cols = 2 if n <= 4 else 3
    rows = (n + cols - 1) // cols
    tw, th, pad = 380, 285, 14
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad), (242, 246, 248))
    draw = ImageDraw.Draw(canvas)

    for idx, cand in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tw + pad)
        y0 = pad + r * (th + pad)
        draw.rectangle([x0, y0, x0 + tw, y0 + th], fill=(255, 255, 255), outline=(190, 204, 214), width=2)

        im = cand.pil_rgb.copy()
        im.thumbnail((tw - 12, th - 12), Image.Resampling.LANCZOS)
        ix = x0 + (tw - im.width) // 2
        iy = y0 + (th - im.height) // 2
        canvas.paste(im, (ix, iy))

        # Crisp high-contrast number badge (#1 .. #6)
        badge_w, badge_h = 54, 34
        draw.rounded_rectangle([x0 + 8, y0 + 8, x0 + 8 + badge_w, y0 + 8 + badge_h], radius=8, fill=(11, 46, 62))
        draw.text((x0 + 21, y0 + 18), f"#{idx + 1}", fill=(255, 255, 255))

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=82, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _unwrap_proxy_target(url: str) -> str:
    """If a URL was already wrapped by TRAMSAI's proxy, unwrap to its canonical target for server-side fetch."""
    try:
        parsed = urlparse(url)
        if parsed.path.endswith("/api/v1/catalog-image"):
            from urllib.parse import parse_qs
            target = (parse_qs(parsed.query).get("url") or [""])[0].strip()
            if target.startswith("https://"):
                return target
    except Exception:
        pass
    return url


async def _download_one(client: httpx.AsyncClient, url: str) -> tuple[str, bytes | None]:
    fetch_url = _unwrap_proxy_target(url)
    if not _is_safe_public_https(fetch_url) or _is_dead_url(fetch_url):
        return fetch_url, None
    try:
        resp = await client.get(fetch_url)
        if resp.status_code in {403, 404, 410, 451}:
            _mark_dead_url(fetch_url)
            return fetch_url, None
        if resp.status_code != 200:
            return fetch_url, None
        ctype = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
        if not ctype.startswith("image/") or "svg" in ctype:
            _mark_dead_url(fetch_url)
            return fetch_url, None
        body = resp.content
        if not body or len(body) > _MAX_FETCH_BYTES:
            return fetch_url, None
        return fetch_url, body
    except Exception:
        return fetch_url, None


def _dedupe_visually(metrics: list[CandidateVisualMetrics], max_keep: int) -> list[CandidateVisualMetrics]:
    """Sort by CV score desc and collapse visually duplicate images (dHash distance <= 6)."""
    ordered = sorted(metrics, key=lambda m: m.total_cv_score, reverse=True)
    kept: list[CandidateVisualMetrics] = []
    for cand in ordered:
        if any(dhash_distance(cand.dhash, ex.dhash) <= 6 for ex in kept):
            continue
        kept.append(cand)
        if len(kept) >= max_keep:
            break
    return kept


def _build_target_description(
    *,
    asset_kind: str,
    brand_name: str | None,
    model_name: str | None,
    vehicle_type_name: str | None,
    implement_category: str | None,
    implement_name: str | None,
    photo_mode: ImplementPhotoMode,
    color_hint: str | None,
) -> str:
    if asset_kind == "implement":
        parts = [
            f"Asset Kind: Agricultural / Fleet Implement",
            f"Category: {implement_category or 'Implement'}",
            f"Exact Name/Subtype: {implement_name or implement_category or 'Implement'}",
            f"Desired Mode: {'STANDALONE implement alone (without tractor/vehicle preferred)' if photo_mode == 'without_vehicle' else 'WITH TRACTOR pulling/operating in field'}",
        ]
    else:
        parts = [
            f"Asset Kind: Fleet Vehicle",
            f"Vehicle Type: {vehicle_type_name or 'Vehicle'}",
            f"Brand: {brand_name or 'Any'}",
            f"Model: {model_name or 'Any matching model'}",
        ]
    if color_hint:
        parts.append(f"Color Hint: {color_hint}")
    return "\n".join(parts)


async def select_best_catalog_images(
    *,
    asset_kind: str,
    brand_name: str | None = None,
    model_name: str | None = None,
    vehicle_type_name: str | None = None,
    vehicle_category_name: str | None = None,
    implement_category: str | None = None,
    implement_name: str | None = None,
    detail_hint: str | None = None,
    color_hint: str | None = None,
    photo_mode: ImplementPhotoMode = "without_vehicle",
    limit: int = 4,
    pool_limit: int = 8,
    registry: ProviderRegistry | None = None,
    verify_with_ai: bool = True,
    inspect_pixels: bool = True,
    timeout_seconds: float = 5.0,
) -> ImageSelectionResult:
    """Search, pixel-inspect, visually dedupe, and optionally Vision-AI verify the best catalog photos."""
    raw_urls = await search_catalog_images(
        asset_kind=asset_kind,
        brand_name=brand_name,
        model_name=model_name,
        vehicle_type_name=vehicle_type_name,
        vehicle_category_name=vehicle_category_name,
        implement_category=implement_category,
        implement_name=implement_name,
        detail_hint=detail_hint,
        photo_mode=photo_mode,
        limit=max(limit, pool_limit),
    )
    if not raw_urls:
        return ImageSelectionResult()

    resolved_color = color_hint or extract_color_hint(f"{detail_hint or ''} {implement_name or ''} {model_name or ''}")

    if not inspect_pixels:
        chosen = raw_urls[:limit]
        return ImageSelectionResult(
            urls=chosen,
            best_url=chosen[0] if chosen else None,
            verified_by_ai=False,
            selection_summary="Metadata-ranked candidates",
            candidate_count_checked=len(raw_urls),
        )

    # Stage 1: Fetch real bytes concurrently & inspect pixel quality
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=2.5),
            follow_redirects=False,
            headers=_FETCH_HEADERS,
        ) as client:
            dl_results = await asyncio.gather(*(_download_one(client, u) for u in raw_urls[:pool_limit]), return_exceptions=True)
    except Exception:
        dl_results = []

    metrics_list: list[CandidateVisualMetrics] = []
    dl_rejected_count = 0
    for rank_idx, item in enumerate(dl_results):
        if isinstance(item, Exception) or not isinstance(item, tuple):
            dl_rejected_count += 1
            continue
        clean_url, img_bytes = item
        if not img_bytes:
            dl_rejected_count += 1
            continue
        # Preserve strong preference for earlier metadata-ranked & exact variant-matched candidates (e.g. EV / Tipper / 855)
        variant_bonus = _exact_variant_bonus(
            clean_url,
            asset_kind=asset_kind,
            model_name=model_name,
            vehicle_type_name=vehicle_type_name,
            implement_name=implement_name,
        )
        meta_bonus = max(0.0, 24.0 - rank_idx * 4.0) + variant_bonus
        m = inspect_candidate_bytes(
            clean_url,
            img_bytes,
            meta_rank_bonus=meta_bonus,
            asset_kind=asset_kind,
            photo_mode=photo_mode,
            color_hint=resolved_color,
        )
        if m is None:
            dl_rejected_count += 1
            continue
        metrics_list.append(m)

    rejected_count = dl_rejected_count

    # Fallback: if network fetch failed for all candidates (e.g. offline test/proxy glitch), keep metadata-ranked URLs
    if not metrics_list:
        fallback_urls = raw_urls[:limit]
        return ImageSelectionResult(
            urls=fallback_urls,
            best_url=fallback_urls[0] if fallback_urls else None,
            verified_by_ai=False,
            selection_summary="Metadata-ranked (live pixel preview unavailable)",
            candidate_count_checked=len(raw_urls),
            candidate_count_rejected=rejected_count,
        )

    deduped = _dedupe_visually(metrics_list, max_keep=max(limit, 6))
    verified_by_ai = False
    summary: str | None = None

    # Stage 2: Single Vision-AI contact-sheet verification & best-image selection
    if verify_with_ai and registry is not None and len(deduped) >= 2:
        try:
            sheet_b64 = await asyncio.to_thread(build_contact_sheet_jpeg, deduped[:6])
            target_desc = _build_target_description(
                asset_kind=asset_kind,
                brand_name=brand_name,
                model_name=model_name,
                vehicle_type_name=vehicle_type_name,
                implement_category=implement_category,
                implement_name=implement_name,
                photo_mode=photo_mode,
                color_hint=resolved_color,
            )
            prompt = _VISION_PICKER_PROMPT.format(count=min(6, len(deduped)), target_desc=target_desc)
            parsed, _usage, _notice = await registry.extract_vision_with_failover(
                preferred_provider=None,
                allow_failover=True,
                instruction_prompt=prompt,
                mime_type="image/jpeg",
                image_base64=sheet_b64,
                images=[("image/jpeg", sheet_b64)],
                accept_any_json=True,
            )
            if isinstance(parsed, dict):
                ranked_raw = parsed.get("ranked")
                best_idx = parsed.get("best_index")
                if isinstance(ranked_raw, list) and ranked_raw:
                    score_by_idx: dict[int, tuple[bool, float, str]] = {}
                    for entry in ranked_raw:
                        if not isinstance(entry, dict):
                            continue
                        try:
                            ti = int(entry.get("index"))
                            sc = float(entry.get("score") or 0.0)
                        except (TypeError, ValueError):
                            continue
                        if 1 <= ti <= min(6, len(deduped)):
                            is_match = bool(entry.get("match", sc >= 40.0))
                            reason = str(entry.get("reason") or "").strip()[:60]
                            score_by_idx[ti] = (is_match, sc, reason)

                    if score_by_idx:
                        verified_by_ai = True
                        matched_pairs: list[tuple[float, CandidateVisualMetrics, str]] = []
                        for i_1, cand in enumerate(deduped[:6], start=1):
                            if i_1 not in score_by_idx:
                                continue
                            is_match, ai_sc, rsn = score_by_idx[i_1]
                            if not is_match:
                                rejected_count += 1
                                continue
                            bonus = 12.0 if best_idx == i_1 else 0.0
                            combined = ai_sc + bonus + min(20.0, cand.total_cv_score * 0.25)
                            matched_pairs.append((combined, cand, rsn))

                        if matched_pairs:
                            matched_pairs.sort(key=lambda t: t[0], reverse=True)
                            deduped = [t[1] for t in matched_pairs]
                            ai_sum = str(parsed.get("summary") or "").strip()[:140]
                            summary = ai_sum or (f"AI-verified best pick ({matched_pairs[0][2]})" if matched_pairs[0][2] else "AI-verified best catalog match")
                        elif best_idx == 0:
                            return ImageSelectionResult(
                                urls=[],
                                best_url=None,
                                verified_by_ai=True,
                                selection_summary=str(parsed.get("summary") or "No candidate matched the target asset visually.")[:140],
                                candidate_count_checked=len(metrics_list),
                                candidate_count_rejected=len(metrics_list),
                            )
        except Exception:
            # Quota/network/provider failure: stay seamlessly on Stage 1 CV ranking
            verified_by_ai = False

    final_metrics = deduped[:limit]
    wrapped_urls = [maybe_wrap_catalog_image_url(m.raw_url) for m in final_metrics]
    if not summary and final_metrics:
        top = final_metrics[0]
        tags = ", ".join(top.notes[:3]) if top.notes else f"{top.width}×{top.height}"
        summary = f"Visual quality #1 ({tags}, score {int(round(top.total_cv_score))})"

    return ImageSelectionResult(
        urls=wrapped_urls,
        best_url=wrapped_urls[0] if wrapped_urls else None,
        verified_by_ai=verified_by_ai,
        selection_summary=summary,
        candidate_count_checked=len(metrics_list) + dl_rejected_count,
        candidate_count_rejected=rejected_count,
    )
