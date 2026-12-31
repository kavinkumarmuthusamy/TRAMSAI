from __future__ import annotations

import base64
import gc
import io
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover
    ort = None  # type: ignore

_SILUETA_URL = "https://huggingface.co/tomjackson2023/rembg/resolve/main/silueta.onnx"
_MODELS_DIR = Path(__file__).resolve().parent / "models"
_CACHE_DIR = Path(tempfile.gettempdir()) / "tramsai_models"

_SESSION_LOCK = threading.Lock()
_CACHED_SESSION: Any = None
_CACHED_MODEL_NAME: str = ""
_SILUETA_FETCH_TRIED = False


def _resolve_model_path(allow_download: bool = True) -> Path | None:
    global _SILUETA_FETCH_TRIED

    local_silueta = _MODELS_DIR / "silueta.onnx"
    if local_silueta.is_file() and local_silueta.stat().st_size > 1_000_000:
        return local_silueta

    cached_silueta = _CACHE_DIR / "silueta.onnx"
    if cached_silueta.is_file() and cached_silueta.stat().st_size > 1_000_000:
        return cached_silueta

    # Try auto-fetching silueta.onnx once on Render/runtime host unless disabled for offline/unit tests
    if allow_download and not _SILUETA_FETCH_TRIED and os.environ.get("TRAMSAI_SKIP_MODEL_DOWNLOAD") != "1":
        _SILUETA_FETCH_TRIED = True
        try:
            import httpx

            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp_file = _CACHE_DIR / "silueta.onnx.tmp"
            with httpx.stream("GET", _SILUETA_URL, follow_redirects=True, timeout=25.0) as resp:
                if resp.status_code == 200:
                    with open(tmp_file, "wb") as out_f:
                        for chunk in resp.iter_bytes(chunk_size=131072):
                            out_f.write(chunk)
                    if tmp_file.stat().st_size > 10_000_000:
                        tmp_file.replace(cached_silueta)
                        return cached_silueta
            if tmp_file.exists():
                tmp_file.unlink(missing_ok=True)
        except Exception:
            pass

    local_u2netp = _MODELS_DIR / "u2netp.onnx"
    if local_u2netp.is_file() and local_u2netp.stat().st_size > 1_000_000:
        return local_u2netp

    return None


def _get_ort_session(allow_download: bool = True) -> tuple[Any, str] | None:
    global _CACHED_SESSION, _CACHED_MODEL_NAME
    if ort is None:
        return None
    with _SESSION_LOCK:
        if _CACHED_SESSION is not None:
            return _CACHED_SESSION, _CACHED_MODEL_NAME
        model_path = _resolve_model_path(allow_download=allow_download)
        if model_path is None:
            return None
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
        so.enable_mem_reuse = True
        sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
        _CACHED_SESSION = sess
        _CACHED_MODEL_NAME = model_path.stem
        return _CACHED_SESSION, _CACHED_MODEL_NAME


def _normalize_bbox(bbox: Sequence[float] | None) -> tuple[int, int, int, int] | None:
    if not bbox or len(bbox) != 4:
        return None
    try:
        vals = [float(v) for v in bbox]
        if max(vals) <= 1.05:
            vals = [v * 1000.0 for v in vals]
        ymin = int(max(0, min(940, round(vals[0]))))
        xmin = int(max(0, min(940, round(vals[1]))))
        ymax = int(max(ymin + 50, min(1000, round(vals[2]))))
        xmax = int(max(xmin + 50, min(1000, round(vals[3]))))
        return (ymin, xmin, ymax, xmax)
    except (TypeError, ValueError):
        return None


def _enhance_clarity_bgr(bgr: np.ndarray) -> np.ndarray:
    """Enhances contrast and crispness on machinery while preserving authentic paint hues and plates."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.65, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    l_blend = cv2.addWeighted(l_ch, 0.55, l_eq, 0.45, 0)
    merged = cv2.cvtColor(cv2.merge([l_blend, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    blurred = cv2.GaussianBlur(merged, (0, 0), 1.0)
    sharpened = cv2.addWeighted(merged, 1.18, blurred, -0.18, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def _onnx_alpha_mask(rgb: np.ndarray, sess: Any, model_name: str) -> np.ndarray:
    h, w = rgb.shape[:2]
    inp_meta = sess.get_inputs()[0]
    inp = cv2.resize(rgb, (320, 320), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    inp = ((inp - mean) / std).transpose(2, 0, 1)[None, ...]
    pred = sess.run(None, {inp_meta.name: inp})[0][0, 0]
    pmin, pmax = float(pred.min()), float(pred.max())
    if pmax > pmin:
        pred = (pred - pmin) / (pmax - pmin)
    prob = cv2.resize(pred.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)

    low_cut = 0.08 if "silueta" in model_name else 0.14
    span = 0.58 if "silueta" in model_name else 0.62
    alpha = np.where(prob > low_cut, np.clip((prob - low_cut) / span * 255.0, 0.0, 255.0), 0.0).astype(np.uint8)
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0.7)
    return alpha


def _grabcut_fallback_alpha(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = min(1.0, 360.0 / float(max(h, w)))
    ws_w = max(48, int(round(w * scale)))
    ws_h = max(48, int(round(h * scale)))
    small = cv2.resize(bgr, (ws_w, ws_h), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
    mask = np.zeros((ws_h, ws_w), dtype=np.uint8)
    rect = (max(2, int(ws_w * 0.06)), max(2, int(ws_h * 0.06)), max(12, int(ws_w * 0.88)), max(12, int(ws_h * 0.88)))
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except cv2.error:
        fg = np.full((ws_h, ws_w), 255, dtype=np.uint8)
    if float((fg > 0).mean()) < 0.08:
        fg = np.full((ws_h, ws_w), 255, dtype=np.uint8)
    alpha = cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(alpha, (5, 5), 0.8)


def process_studio_cutout(
    raw_bytes: bytes,
    subject_bbox: Sequence[float] | None = None,
    canvas_width: int = 960,
    canvas_height: int = 720,
    allow_model_download: bool = True,
) -> tuple[bytes, str]:
    """
    Produces a Render-safe transparent catalog PNG:
      1) Auto-orients EXIF rotation and caps working decode at 1024px (Render 512MB RAM safe)
      2) Optionally pre-crops loosely around AI subject_bbox to eliminate distant trees/tarps
      3) Runs lightweight silueta / u2netp semantic cutout (with GrabCut fallback if offline)
      4) Polishes clarity & lighting (LAB CLAHE + crisp sharpen)
      5) Centers & expands subject cleanly onto a 960x720 RGBA studio frame with soft floor shadow.
    Returns (png_bytes, base64_ascii).
    """
    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
        oriented = ImageOps.exif_transpose(pil_img).convert("RGB")
        if max(oriented.size) > 1024:
            oriented.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        rgb = np.array(oriented)

    norm_bbox = _normalize_bbox(subject_bbox)
    if norm_bbox is not None:
        h0, w0 = rgb.shape[:2]
        y1 = max(0, int((norm_bbox[0] - 35) / 1000.0 * h0))
        x1 = max(0, int((norm_bbox[1] - 35) / 1000.0 * w0))
        y2 = min(h0, int((norm_bbox[2] + 35) / 1000.0 * h0))
        x2 = min(w0, int((norm_bbox[3] + 35) / 1000.0 * w0))
        if (y2 - y1) >= 48 and (x2 - x1) >= 48:
            rgb = rgb[y1:y2, x1:x2]

    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    enhanced_bgr = _enhance_clarity_bgr(bgr)
    enhanced_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)

    sess_pair = _get_ort_session(allow_download=allow_model_download)
    if sess_pair is not None:
        sess, m_name = sess_pair
        alpha = _onnx_alpha_mask(rgb, sess, m_name)
    else:
        alpha = _grabcut_fallback_alpha(bgr)

    ys, xs = np.where(alpha > 25)
    if len(ys) < 120 or len(xs) < 120:
        alpha = np.full((h, w), 255, dtype=np.uint8)
        ys, xs = np.where(alpha > 25)

    y0 = max(0, int(ys.min()) - 4)
    y1 = min(h, int(ys.max()) + 4)
    x0 = max(0, int(xs.min()) - 4)
    x1 = min(w, int(xs.max()) + 4)

    sub_rgb = enhanced_rgb[y0:y1, x0:x1]
    sub_a = alpha[y0:y1, x0:x1]

    pad_x = int(canvas_width * 0.095)
    pad_top = int(canvas_height * 0.085)
    pad_bottom = int(canvas_height * 0.115)
    max_w = max(64, canvas_width - 2 * pad_x)
    max_h = max(64, canvas_height - pad_top - pad_bottom)

    sh, sw = sub_rgb.shape[:2]
    fit_scale = min(max_w / float(max(1, sw)), max_h / float(max(1, sh)))
    new_w = max(1, int(round(sw * fit_scale)))
    new_h = max(1, int(round(sh * fit_scale)))

    interp = cv2.INTER_AREA if fit_scale < 1.0 else cv2.INTER_CUBIC
    resized_rgb = cv2.resize(sub_rgb, (new_w, new_h), interpolation=interp)
    resized_a = cv2.resize(sub_a, (new_w, new_h), interpolation=interp)

    dx = (canvas_width - new_w) // 2
    dy = pad_top + (max_h - new_h) // 2

    shadow = np.zeros((canvas_height, canvas_width, 4), dtype=np.uint8)
    sh_cx = canvas_width // 2
    sh_cy = min(canvas_height - int(canvas_height * 0.045), dy + new_h - max(4, int(new_h * 0.03)))
    sh_rx = max(30, int(new_w * 0.38))
    sh_ry = max(8, int(canvas_height * 0.030))
    cv2.ellipse(shadow, (sh_cx, sh_cy), (sh_rx, sh_ry), 0, 0, 360, (15, 23, 42, 70), -1)
    shadow[:, :, 3] = cv2.GaussianBlur(shadow[:, :, 3], (0, 0), sigmaX=max(8.0, sh_rx * 0.07))

    out_img = Image.fromarray(shadow, mode="RGBA")
    fg_img = Image.fromarray(np.dstack([resized_rgb, resized_a]), mode="RGBA")
    out_img.alpha_composite(fg_img, dest=(dx, dy))

    buf = io.BytesIO()
    out_img.save(buf, format="PNG", optimize=True)
    png_bytes = buf.getvalue()
    gc.collect()
    return png_bytes, base64.b64encode(png_bytes).decode("ascii")
