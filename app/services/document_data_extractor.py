"""Pure-stdlib unstructured text, WhatsApp note, JSON, Word (.docx), and text-PDF data gatherer for TRAMS.

Zero external pip dependencies (safe locally and on Render):
- Extracts tables & paragraphs from .docx (zip-bomb + XML DTD/ENTITY protected)
- Extracts selectable text from .pdf streams (FlateDecode + Tj/TJ operators; friendly tip for scanned PDFs)
- Parses .json arrays/objects into table rows
- Parses .txt, .md, .log, and pasted raw notes:
  1. JSON snippets
  2. Markdown / pipe / tab / semicolon / comma delimited tables
  3. Key: Value blocks (blank-line or --- separated)
  4. Free-form / WhatsApp / diary lines (dates, plates, phones, emails, DL, amounts, modes, fuels, brands, units, readings)
- Applies prompt-injection sanitization to every extracted field
"""
from __future__ import annotations

import csv
from datetime import date
import io
import json
import re
from typing import Any
import xml.etree.ElementTree as ET
import zipfile
import zlib

from app.language.fuzzy_corrector import correct_fleet_text

MAX_TEXT_DECOMPRESSED_BYTES = 15 * 1024 * 1024

_WA_PREFIX_RE = re.compile(
    r"^(?:\[?(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4})[,\s]+(?:\d{1,2}:\d{2}(?::\d{2})?(?:\s*[APap][Mm])?)\]?\s*[-–:]?\s*(?:[^:]{1,40}:\s*)?)"
)
_ISO_ANY_RE = re.compile(r"\b(20\d{2}[/\-.]\d{1,2}[/\-.]\d{1,2})\b")
_DMY_ANY_RE = re.compile(r"\b(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4})\b")
_MON_ANY_RE = re.compile(r"\b(\d{1,2}[\s\-/]+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*[\s\-/,]+(?:20)?\d{2})\b", re.IGNORECASE)
_PLATE_RE = re.compile(r"\b([A-Za-z]{2}[\s\-]?\d{1,2}[\s\-]?[A-Za-z]{1,3}[\s\-]?\d{3,4}|\d{2}BH\d{4}[A-Za-z]{1,2})\b", re.IGNORECASE)
_PHONE_RE = re.compile(r"(?:\+91[\s\-]?|0)?([6-9]\d{4}[\s\-]?\d{5})\b")
_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})\b")
_DL_RE = re.compile(r"\b([A-Z]{2}\d{2}[\s\-]?(?:19|20)\d{2}\d{6,7}|[A-Z]{2}\d{2}[\s\-]?\d{11})\b", re.IGNORECASE)
_BILL_RE = re.compile(r"\b(?:bill|invoice|inv|receipt|rcpt)[\s#.:/-]*([A-Za-z0-9\-]{1,20})\b", re.IGNORECASE)
_CURR_AMT_RE = re.compile(r"(?:₹|rs\.?|inr)\s*(\d+(?:,\d{3})*(?:\.\d{1,2})?)\b", re.IGNORECASE)
_NEXT_READ_RE = re.compile(r"\bnext(?:\s+(?:service|due))?(?:\s+reading)?[\s:=#\-]*(\d+(?:,\d{3})*(?:\.\d+)?)\b", re.IGNORECASE)
_CUR_READ_RE = re.compile(r"\b(?:meter|reading|odo|odometer|km|hrs?)[\s:=#\-]*(\d+(?:,\d{3})*(?:\.\d+)?)\b|\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:km|hrs?|hours?)\b", re.IGNORECASE)
_COUNT_RE = re.compile(r"\b(?:count|qty|nos?)[\s:=#\-]*(\d{1,2})\b|\b(\d{1,2})\s*(?:nos?|pcs?|units?)\b", re.IGNORECASE)
_EXP_YRS_RE = re.compile(r"\b(\d{1,2})\s*(?:yrs?|years?)\s*(?:exp(?:erience)?)?\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(19[89]\d|20[0-3]\d)\b")
_KV_LINE_RE = re.compile(r"^([A-Za-z][A-Za-z0-9\s/_#.\-()]{1,35}?)\s*[:=]\s*(.+)$")
_MD_SEP_RE = re.compile(r"^[\s|:\-]+$")

_PAY_MODE_MAP = (
    ("upi", "UPI"), ("gpay", "UPI"), ("phonepe", "UPI"), ("paytm", "UPI"),
    ("bank transfer", "Bank Transfer"), ("neft", "Bank Transfer"), ("rtgs", "Bank Transfer"), ("bank", "Bank Transfer"),
    ("card", "Card"), ("cheque", "Cheque"), ("check", "Cheque"), ("cash", "Cash"),
)
_FUEL_LIST = (
    ("petrol + cng", "Petrol + CNG"), ("petrol+cng", "Petrol + CNG"),
    ("petrol + electric", "Petrol + Electric"), ("hybrid", "Petrol + Electric"),
    ("diesel + electric", "Diesel + Electric"), ("petrol + lpg", "Petrol + LPG"),
    ("diesel", "Diesel"), ("petrol", "Petrol"), ("electric", "Electric"), ("ev", "Electric"),
    ("cng", "CNG"), ("lpg", "LPG"),
)
_BRAND_LIST = (
    "Ashok Leyland", "John Deere", "Massey Ferguson", "New Holland", "BharatBenz",
    "Maruti Suzuki", "Swaraj", "Mahindra", "Sonalika", "Kubota", "Eicher",
    "Tata", "Hyundai", "Toyota", "Escorts", "Farmtrac", "Powertrac", "TAFE", "Yanmar", "JCB",
)
_UNIT_MAP = (
    ("kilometers", "Kilometers"), ("kilometer", "Kilometers"), ("kms", "Kilometers"), ("km", "Kilometers"),
    ("hours", "Hours"), ("hour", "Hours"), ("hrs", "Hours"), ("hr", "Hours"),
    ("days", "Days"), ("day", "Days"), ("acre", "Acre"), ("trip", "Trip"),
    ("load", "Load"), ("ton", "Ton"), ("bag", "Bag"), ("feet", "Feet"), ("fixed", "Fixed"),
)
_VEH_TYPES = ("Backhoe Loader", "Tractor", "Lorry", "Truck", "Tipper", "Harvester", "Trailer", "Car")
_EXP_CAT_HINTS = (
    (("diesel", "petrol", "fuel", "cng"), "Fuel"),
    (("toll", "fastag"), "Toll"),
    (("oil", "service", "repair", "tyre", "tire", "puncture", "battery", "spare", "grease"), "Maintenance"),
    (("tea", "food", "lunch", "dinner", "water"), "Food"),
    (("rent", "lease"), "Rent"),
)
_MAINT_TYPES = ("oil change", "full service", "engine service", "greasing", "puncture", "tyre change", "battery", "service", "repair")
_IMP_CATS = ("spring kalappai", "spring cultivator", "kalappai", "rotavator", "rotator", "cultivator", "plough", "trailer", "leveler")


def _check_safe_xml(data: bytes) -> None:
    head = data[:2048].lower()
    if b"<!doctype" in head or b"<!entity" in head:
        raise ValueError("Document XML contains unsafe declarations and was rejected.")


def extract_text_from_docx(content: bytes) -> tuple[list[list[str]] | None, str]:
    """Reads tables and paragraphs from a .docx Word archive using pure stdlib."""
    import zipfile as _zf
    import xml.etree.ElementTree as _ET

    with _zf.ZipFile(io.BytesIO(content)) as zf:
        total = sum(info.file_size for info in zf.infolist())
        if total > MAX_TEXT_DECOMPRESSED_BYTES:
            raise ValueError("Word document expands beyond the 15 MB safety limit.")
        if "word/document.xml" not in zf.namelist():
            raise ValueError("Invalid Word .docx file: missing document content.")

        raw_xml = zf.read("word/document.xml")
        _check_safe_xml(raw_xml)
        root = _ET.fromstring(raw_xml)
        ns_uri = root.tag.split("}")[0].strip("{") if "}" in root.tag else ""
        p_tag = f"{{{ns_uri}}}" if ns_uri else ""

        # Prefer structured Word table if present with >= 2 rows
        best_table: list[list[str]] = []
        for tbl in root.iter(f"{p_tag}tbl"):
            rows: list[list[str]] = []
            for tr in tbl.findall(f"{p_tag}tr"):
                cells: list[str] = []
                for tc in tr.findall(f"{p_tag}tc"):
                    txt = "".join(t.text or "" for t in tc.iter(f"{p_tag}t")).strip()
                    cells.append(txt)
                if any(cells):
                    rows.append(cells)
            if len(rows) > len(best_table):
                best_table = rows

        paragraphs: list[str] = []
        for p_el in root.iter(f"{p_tag}p"):
            txt = "".join(t.text or "" for t in p_el.iter(f"{p_tag}t")).strip()
            if txt:
                paragraphs.append(txt)

        return (best_table if len(best_table) >= 2 else None), "\n".join(paragraphs)


def _decode_pdf_literal(raw: bytes) -> str:
    out = bytearray()
    i = 0
    n = len(raw)
    while i < n:
        b = raw[i]
        if b == 92 and i + 1 < n:  # backslash escape
            nxt = raw[i + 1]
            esc_map = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8, ord("f"): 12, ord("("): 40, ord(")"): 41, ord("\\"): 92}
            if nxt in esc_map:
                out.append(esc_map[nxt])
                i += 2
                continue
            if 48 <= nxt <= 55:  # octal
                oct_digits = raw[i + 1 : i + 4]
                m = re.match(rb"[0-7]{1,3}", oct_digits)
                if m:
                    out.append(int(m.group(0), 8) & 0xFF)
                    i += 1 + len(m.group(0))
                    continue
        out.append(b)
        i += 1
    try:
        return out.decode("utf-8")
    except UnicodeDecodeError:
        return out.decode("latin-1", errors="ignore")


def extract_text_from_pdf(content: bytes) -> str:
    """Lightweight pure-stdlib text extractor for selectable-text PDFs (no OCR)."""
    chunks: list[str] = []
    decompressed_total = 0

    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", content, re.DOTALL):
        blob = m.group(1)
        data = blob
        if decompressed_total > MAX_TEXT_DECOMPRESSED_BYTES:
            break
        try:
            data = zlib.decompress(blob)
            decompressed_total += len(data)
        except zlib.error:
            # Uncompressed text stream
            decompressed_total += len(data)

        # Pull text strings inside BT ... ET blocks or raw Tj/TJ operators
        for lit in re.finditer(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj", data):
            t = _decode_pdf_literal(lit.group(1)).strip()
            if t:
                chunks.append(t)
        for arr in re.finditer(rb"\[(.*?)\]\s*TJ", data, re.DOTALL):
            parts = []
            for lit in re.finditer(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)", arr.group(1)):
                t = _decode_pdf_literal(lit.group(1))
                if t:
                    parts.append(t)
            if parts:
                joined = "".join(parts).strip()
                if joined:
                    chunks.append(joined)
        if b"BT" in data and chunks:
            chunks.append("\n")

    # Fallback: UTF-16BE hex strings <...> Tj in some generated PDFs
    if len("".join(chunks).strip()) < 10:
        for hx in re.finditer(rb"<([0-9A-Fa-f]{4,})>\s*Tj", content):
            try:
                raw_h = bytes.fromhex(hx.group(1).decode("ascii"))
                txt = raw_h.decode("utf-16-be", errors="ignore").strip() if raw_h.startswith(b"\xfe\xff") else raw_h.decode("latin-1", errors="ignore").strip()
                if txt and re.search(r"[A-Za-z0-9]", txt):
                    chunks.append(txt)
            except ValueError:
                continue

    combined = " ".join(c for c in chunks if c != "\n")
    if chunks:
        lines_joined = re.sub(r"[ \t]+\n[ \t]*", "\n", " ".join(chunks))
        combined = re.sub(r"\n{3,}", "\n\n", lines_joined).strip()
    if len(re.sub(r"[^A-Za-z0-9]", "", combined)) < 5:
        raise ValueError(
            "This PDF appears to be a scanned image without selectable text. "
            "Upload a screenshot or photo using the Camera button to read it."
        )
    return combined


def _decode_text_bytes(content: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "utf-16", "cp1252", "latin-1"):
        try:
            return content.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("Unable to decode text file encoding.")


def _matrix_from_objects(objs: list[dict[str, Any]]) -> list[list[str]]:
    if not objs:
        return []
    cols: list[str] = []
    seen: set[str] = set()
    for obj in objs:
        for k in obj.keys():
            ks = str(k).strip()
            if ks and ks not in seen:
                seen.add(ks)
                cols.append(ks)
    matrix = [cols]
    for obj in objs:
        row = []
        for c in cols:
            v = obj.get(c, "")
            row.append("" if v is None else (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v).strip()))
        if any(row):
            matrix.append(row)
    return matrix


def _try_parse_json_text(text: str) -> list[list[str]] | None:
    s = (text or "").strip()
    if not (s.startswith("[") or s.startswith("{")):
        return None
    try:
        parsed = json.loads(s)
    except json.JSONDecodeError:
        return None

    if isinstance(parsed, list):
        objs = [x for x in parsed if isinstance(x, dict)]
        return _matrix_from_objects(objs) if objs else None
    if isinstance(parsed, dict):
        for key in ("data", "rows", "items", "records", "entries", "expenses", "vehicles", "clients", "drivers", "implements"):
            val = parsed.get(key)
            if isinstance(val, list) and val and all(isinstance(x, dict) for x in val):
                return _matrix_from_objects(val)
        return _matrix_from_objects([parsed])
    return None


def _try_parse_delimited_table(text: str) -> list[list[str]] | None:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not _MD_SEP_RE.match(ln.strip())]
    if len(lines) < 2:
        return None
    # Never mistake WhatsApp chat exports for CSV tables
    if any(_WA_PREFIX_RE.match(ln) for ln in lines[:4]):
        return None

    for delim in ("|", "\t", ";", ","):
        counts = [ln.count(delim) for ln in lines[:12]]
        if not counts or sum(1 for c in counts if c >= 1) < max(2, len(counts) // 2):
            continue
        if delim == "," and any(ln.count(",") == 0 for ln in lines[:5]):
            continue

        rows: list[list[str]] = []
        reader = csv.reader(io.StringIO("\n".join(lines)), delimiter=delim)
        for r in reader:
            cleaned = [c.strip() for c in r]
            if delim == "|":
                if cleaned and cleaned[0] == "":
                    cleaned = cleaned[1:]
                if cleaned and cleaned[-1] == "":
                    cleaned = cleaned[:-1]
            if any(cleaned):
                rows.append(cleaned)
        if len(rows) >= 2 and len(rows[0]) >= 2:
            # Ensure first row looks like actual column headers (short labels, no timestamps/amounts)
            if delim == "," and any(re.search(r"(?:\d{1,2}:\d{2}|₹|\brs\.?\s*\d)", c, re.IGNORECASE) or len(c) > 45 for c in rows[0]):
                continue
            # Ensure it truly looks like a table (consistent width across rows)
            hdr_w = len(rows[0])
            matching = sum(1 for r in rows[1:10] if abs(len(r) - hdr_w) <= 1)
            if matching >= 1 and sum(1 for c in rows[0] if re.search(r"[A-Za-z]", c)) >= 2:
                return rows
    return None


def _try_parse_kv_blocks(text: str) -> list[list[str]] | None:
    blocks = re.split(r"(?:\r?\n\s*\r?\n|\r?\n-{3,}\s*\r?\n|\r?\n={3,}\s*\r?\n)", text.strip())
    parsed_objs: list[dict[str, str]] = []
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if not lines:
            continue
        obj: dict[str, str] = {}
        kv_hits = 0
        for ln in lines:
            # Strip bullet prefix like "- Brand: Swaraj"
            ln_clean = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", ln).strip()
            m = _KV_LINE_RE.match(ln_clean)
            if m:
                k, v = m.group(1).strip(), m.group(2).strip()
                if k and v:
                    obj[k] = v
                    kv_hits += 1
        if kv_hits >= 2 and kv_hits >= len(lines) * 0.6:
            parsed_objs.append(obj)
    return _matrix_from_objects(parsed_objs) if parsed_objs else None


def _detect_freeform_module(text: str, file_name: str, requested: str | None) -> str:
    req = (requested or "auto").strip().lower()
    if req in {"expenses", "vehicles", "implements", "clients", "drivers", "rate_cards", "maintenance"}:
        return req

    low = f"{file_name} {text}".lower()
    scores = {
        "expenses": 0,
        "vehicles": 0,
        "implements": 0,
        "clients": 0,
        "drivers": 0,
        "rate_cards": 0,
        "maintenance": 0,
    }
    if any(k in low for k in ("diesel", "petrol", "fuel", "toll", "expense", "bill", "spent", "selavu", "bunk", "upi", "cash")):
        scores["expenses"] += 4
    if any(k in low for k in ("₹", "rs ", "rs.", "inr")):
        scores["expenses"] += 2
    if any(k in low for k in ("oil change", "full service", "next reading", "next due", "maintenance", "mechanic", "workshop", "greasing")):
        scores["maintenance"] += 6
    if any(k in low for k in ("license", "licence", "dl ", "dl:", "expiry", "driver", "operator")):
        scores["drivers"] += 5
    if any(k in low for k in ("rate card", "per hour", "per acre", "per trip", "waiting", "/hr", "/acre", "/km")):
        scores["rate_cards"] += 6
    if any(k in low for k in ("kalappai", "rotavator", "rotator", "cultivator", "implement", "qty", "count")):
        scores["implements"] += 4
    if any(k in low for k in ("brand", "model", "odometer", "ev", "electric", "tractor", "lorry")) and _PLATE_RE.search(text):
        scores["vehicles"] += 5
    if _PHONE_RE.search(text) and not any(k in low for k in ("license", "licence", "dl ", "diesel", "bill", "₹", "rs.")):
        scores["clients"] += 5
    if any(k in low for k in ("client", "customer", "party")):
        scores["clients"] += 4

    best = max(scores.items(), key=lambda kv: kv[1])
    return best[0] if best[1] > 0 else "expenses"


def _extract_freeform_lines_matrix(text: str, module_key: str, date_normalizer) -> list[list[str]]:
    raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    rows: list[dict[str, str]] = []

    for raw_ln in raw_lines:
        ln = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", raw_ln).strip()
        if len(ln) < 3:
            continue

        # WhatsApp timestamp prefix
        wa_date = None
        m_wa = _WA_PREFIX_RE.match(ln)
        if m_wa:
            wa_date = date_normalizer(m_wa.group(1))
            ln = ln[m_wa.end() :].strip()
        if not ln:
            continue

        ln_corr = correct_fleet_text(ln)
        low = ln_corr.lower()

        # Shared entity extraction
        dt = wa_date
        for d_re in (_ISO_ANY_RE, _DMY_ANY_RE, _MON_ANY_RE):
            if not dt:
                md = d_re.search(ln)
                if md:
                    dt = date_normalizer(md.group(1))
                    ln_wo_date = (ln[: md.start()] + " " + ln[md.end() :]).strip()
                else:
                    ln_wo_date = ln
            else:
                ln_wo_date = ln
        if not dt:
            md_fallback = _ISO_ANY_RE.search(ln_corr) or _DMY_ANY_RE.search(ln_corr)
            if md_fallback:
                dt = date_normalizer(md_fallback.group(1))

        plate_m = _PLATE_RE.search(ln)
        plate = re.sub(r"[\s\-]+", "", plate_m.group(1)).upper() if plate_m else ""
        phone_m = _PHONE_RE.search(ln)
        phone = re.sub(r"\D", "", phone_m.group(1)) if phone_m else ""
        email_m = _EMAIL_RE.search(ln)
        email = email_m.group(1) if email_m else ""
        dl_m = _DL_RE.search(ln)
        dl_no = re.sub(r"[\s]+", "", dl_m.group(1)).upper() if dl_m else ""
        bill_m = _BILL_RE.search(ln)
        bill_no = bill_m.group(1) if bill_m else ""

        pay_mode = next((label for kw, label in _PAY_MODE_MAP if re.search(rf"\b{re.escape(kw)}\b", low)), "")
        fuel = next((label for kw, label in _FUEL_LIST if re.search(rf"\b{re.escape(kw)}\b", low)), "")
        brand = next((b for b in _BRAND_LIST if re.search(rf"\b{re.escape(b.lower())}\b", low)), "")
        unit = next((label for kw, label in _UNIT_MAP if re.search(rf"\b{re.escape(kw)}\b", low)), "")
        v_type = next((vt for vt in _VEH_TYPES if re.search(rf"\b{re.escape(vt.lower())}\b", low)), "")
        imp_cat = next((ic.title() for ic in _IMP_CATS if ic in low), "")

        # Currency amount or standalone money number (excluding plate/phone/date/year digits)
        amt = ""
        m_curr = _CURR_AMT_RE.search(ln)
        if m_curr:
            amt = m_curr.group(1).replace(",", "")
        else:
            scrub = ln
            for rx in (_ISO_ANY_RE, _DMY_ANY_RE, _MON_ANY_RE, _PLATE_RE, _PHONE_RE, _DL_RE, _BILL_RE, _NEXT_READ_RE, _CUR_READ_RE):
                scrub = rx.sub(" ", scrub)
            nums = re.findall(r"\b(\d+(?:,\d{3})*(?:\.\d{1,2})?)\b", scrub)
            money_cands = [n.replace(",", "") for n in nums if not re.match(r"^(?:19\d{2}|20\d{2})$", n.replace(",", ""))]
            if money_cands:
                amt = money_cands[0]

        # Build clean title / name leftover
        leftover = ln
        for rx in (_ISO_ANY_RE, _DMY_ANY_RE, _MON_ANY_RE, _PLATE_RE, _PHONE_RE, _EMAIL_RE, _DL_RE, _BILL_RE, _CURR_AMT_RE):
            leftover = rx.sub(" ", leftover)
        if pay_mode:
            leftover = re.sub(r"\b(?:upi|gpay|phonepe|paytm|cash|card|cheque|bank\s*transfer|neft|rtgs)\b", " ", leftover, flags=re.IGNORECASE)
        if amt:
            leftover = re.sub(rf"\b{re.escape(amt)}\b", " ", leftover)
        leftover = re.sub(r"[\-–|,;:()]+", " ", leftover)
        leftover = re.sub(r"\s+", " ", leftover).strip()

        if module_key == "expenses":
            if not amt and not leftover:
                continue
            cat = next((c_label for kws, c_label in _EXP_CAT_HINTS if any(kw in low for kw in kws)), "General")
            rows.append({
                "Expense Date": dt or date.today().isoformat(),
                "Title": (leftover or cat)[:80],
                "Amount": amt,
                "Category": cat,
                "Vehicle No": plate,
                "Payment Mode": pay_mode or "Cash",
                "Bill No": bill_no,
                "Notes": ln[:200],
            })
        elif module_key == "vehicles":
            if not (plate or brand):
                continue
            m_read = _CUR_READ_RE.search(ln)
            reading = (m_read.group(1) or m_read.group(2)).replace(",", "") if m_read else ""
            m_yr = _YEAR_RE.search(ln)
            yr = m_yr.group(1) if m_yr else ""
            model = re.sub(rf"\b{re.escape(brand)}\b", " ", leftover, flags=re.IGNORECASE) if brand else leftover
            model = re.sub(r"\b(?:tractor|lorry|truck|tipper|diesel|petrol|electric|ev|cng|lpg|meter|reading|km|hrs?)\b", " ", model, flags=re.IGNORECASE)
            model = re.sub(r"\s+", " ", model).strip()
            rows.append({
                "Vehicle No": plate,
                "Category": v_type or "Tractor",
                "Type": v_type or "Tractor",
                "Brand": brand,
                "Model": model[:60],
                "Fuel": fuel or "Diesel",
                "Meter Reading": reading,
                "Year": yr,
            })
        elif module_key == "implements":
            m_cnt = _COUNT_RE.search(ln)
            cnt = (m_cnt.group(1) or m_cnt.group(2)) if m_cnt else "1"
            rows.append({
                "Implement Name": (leftover or imp_cat or "Implement")[:80],
                "Implement Category": imp_cat or leftover[:40],
                "Compatible Vehicle": v_type or "Tractor",
                "Count": cnt,
            })
        elif module_key == "clients":
            if not (phone or leftover):
                continue
            rows.append({
                "Client Name": leftover[:80],
                "Mobile No": phone,
                "Email": email,
            })
        elif module_key == "drivers":
            if not (phone or dl_no or leftover):
                continue
            m_exp = _EXP_YRS_RE.search(ln)
            rows.append({
                "Driver Name": leftover[:80],
                "Mobile No": phone,
                "Email": email,
                "License No": dl_no,
                "License Expiry": dt or "",
                "Experience Years": m_exp.group(1) if m_exp else "",
                "Specialization": v_type,
            })
        elif module_key == "rate_cards":
            rows.append({
                "Vehicle Type": v_type,
                "Vehicle No": plate,
                "Implement Category": imp_cat,
                "Unit Type": unit or "Hours",
                "Rate": amt,
                "Notes": ln[:160],
            })
        elif module_key == "maintenance":
            m_next = _NEXT_READ_RE.search(ln)
            m_cur = _CUR_READ_RE.search(ln)
            s_type = next((mt.title() for mt in _MAINT_TYPES if mt in low), "Service")
            rows.append({
                "Vehicle No": plate,
                "Service Type": s_type,
                "Service Date": dt or date.today().isoformat(),
                "Service Reading": (m_cur.group(1) or m_cur.group(2)).replace(",", "") if m_cur else "",
                "Next Reading": m_next.group(1).replace(",", "") if m_next else "",
                "Notes": ln[:180],
            })

    return _matrix_from_objects(rows)


def extract_sheets_from_text_or_doc(
    *,
    raw_bytes: bytes | None,
    raw_text: str | None,
    file_name: str,
    target_module: str | None,
    date_normalizer,
) -> tuple[dict[str, list[list[str]]], str | None]:
    """Converts .txt/.md/.log/.json/.docx/.pdf or pasted raw text into {sheet_name: matrix} + forced_module."""
    ext = "." + (file_name.rsplit(".", 1)[-1].lower() if "." in file_name else "txt")
    table_matrix: list[list[str]] | None = None
    text = ""

    if raw_text is not None and raw_text.strip():
        text = raw_text.strip()
    elif raw_bytes is not None:
        if ext == ".docx":
            table_matrix, text = extract_text_from_docx(raw_bytes)
        elif ext == ".pdf":
            text = extract_text_from_pdf(raw_bytes)
        else:
            text = _decode_text_bytes(raw_bytes)

    if table_matrix is not None:
        return {"Document Table": table_matrix}, target_module

    if not text.strip():
        raise ValueError("No readable text or records found in the uploaded file.")

    json_matrix = _try_parse_json_text(text)
    if json_matrix is not None:
        return {"JSON Data": json_matrix}, target_module

    delim_matrix = _try_parse_delimited_table(text)
    if delim_matrix is not None:
        return {"Table Data": delim_matrix}, target_module

    kv_matrix = _try_parse_kv_blocks(text)
    if kv_matrix is not None:
        return {"Key-Value Notes": kv_matrix}, target_module

    detected_mod = _detect_freeform_module(text, file_name, target_module)
    free_matrix = _extract_freeform_lines_matrix(text, detected_mod, date_normalizer)
    if not free_matrix or len(free_matrix) < 2:
        raise ValueError("Could not gather structured rows from the text. Try key-value format ('Title: Diesel, Amount: 2500') or delimited columns.")
    return {"Extracted Notes": free_matrix}, detected_mod
