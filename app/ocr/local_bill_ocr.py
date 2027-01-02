import io
import re
import shutil
from typing import Any

_PLATE_RE = re.compile(
    r"\b([A-Z]{2}(?:\s*-?\s*\d{1,2}(?:[A-Z]{1,3}|\s+(?!(?:oil|gas|tea|tax|fee|km|kms|hr|hrs|rs|la|ku|da|for|add|pay|new)\b)[A-Z]{1,2})\s*-?\s*\d{1,4}|\s*-?\s*\d{2}\s+\d{3,4}|-?\d{4,6}))\b",
    re.IGNORECASE,
)

_MONTHS = {
    "jan": "01", "feb": "02", "mar": "03", "apr": "04", "may": "05", "jun": "06",
    "jul": "07", "aug": "08", "sep": "09", "sept": "09", "oct": "10", "nov": "11", "dec": "12",
}


def try_local_image_ocr(raw_bytes: bytes) -> str | None:
    """Attempts optional on-box Tesseract OCR when binary + Pillow/pytesseract exist; never fails if missing."""
    if not shutil.which("tesseract"):
        return None
    try:
        from PIL import Image  # type: ignore
        import pytesseract  # type: ignore
    except Exception:
        return None

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            gray = img.convert("L")
            txt = pytesseract.image_to_string(gray)
            cleaned = (txt or "").strip()
            return cleaned if len(cleaned) >= 4 else None
    except Exception:
        return None


def _norm_plate(text: str) -> str | None:
    labeled = re.search(
        r"\b(?:veh(?:icle)?|reg(?:istration)?)\s*(?:no|num|number)?\s*[:#=-]?\s*([A-Z]{2}[\s-]?\d{1,2}[\s-]?[A-Z]{0,3}[\s-]?\d{3,4})\b",
        text or "",
        re.IGNORECASE,
    )
    if labeled:
        return re.sub(r"[\s-]+", "", labeled.group(1).upper())
    m = _PLATE_RE.search(text or "")
    if not m:
        return None
    return re.sub(r"[\s-]+", "", m.group(1).upper())


def _parse_date(text: str) -> str | None:
    m_iso = re.search(r"\b(20\d{2})[-/.](\d{1,2})[-/.](\d{1,2})\b", text)
    if m_iso:
        return f"{m_iso.group(1)}-{int(m_iso.group(2)):02d}-{int(m_iso.group(3)):02d}"

    m_dmy = re.search(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](20\d{2}|\d{2})\b", text)
    if m_dmy:
        d, mo, yr = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        if yr < 100:
            yr += 2000
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{yr:04d}-{mo:02d}-{d:02d}"

    m_txt = re.search(
        r"\b(\d{1,2})[\s-]+(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*[\s,-]+(20\d{2})\b",
        text,
        re.IGNORECASE,
    )
    if m_txt:
        mo_s = _MONTHS[m_txt.group(2).lower()]
        return f"{int(m_txt.group(3)):04d}-{mo_s}-{int(m_txt.group(1)):02d}"

    m_mdy = re.search(
        r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*[\s-]+(\d{1,2})[\s,]+(20\d{2})\b",
        text,
        re.IGNORECASE,
    )
    if m_mdy:
        mo_s = _MONTHS[m_mdy.group(1).lower()]
        return f"{int(m_mdy.group(3)):04d}-{mo_s}-{int(m_mdy.group(2)):02d}"
    return None


def _clean_num(val: str) -> float | None:
    try:
        return round(float(val.replace(",", "").strip()), 2)
    except ValueError:
        return None


def parse_trams_ocr_text(
    raw_text: str,
    expected_kind: str = "auto",
    vehicle_hint: str | None = None,
) -> dict[str, Any]:
    """Deterministic TRAMS-trained parser extracting max fields from OCR/receipt/meter/DL text at 0 tokens."""
    text = (raw_text or "").strip()
    low = text.lower()
    exp = (expected_kind or "auto").strip().lower()
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines() if ln.strip()]

    plate = _norm_plate(text) or (re.sub(r"[\s-]+", "", vehicle_hint.upper()) if vehicle_hint else None)
    bill_date = _parse_date(text)

    # 1. Check Driver License / DL (Sarathi / Parivahan Indian DL formats)
    dl_m = re.search(
        r"\b(?:dl\s*(?:no|number)?\s*[:#=-]?\s*)?([A-Z]{2}\s*-?\s*\d{2}[A-Z]?\s*[-]?(?:19|20)\d{2}[\s-]?\d{5,8})\b",
        text,
        re.IGNORECASE,
    )
    is_dl = exp == "driver_license" or (dl_m is not None and any(k in low for k in ("driving", "licence", "license", "transport", "sarathi", "dl", "valid", "validity")))
    if is_dl and dl_m:
        lic_no = re.sub(r"\s+", " ", dl_m.group(1)).strip().upper()
        name_m = re.search(r"(?:name|s/o|w/o|d/o)\s*[:=-]?\s*([A-Z][A-Za-z\s.]{2,40})", text, re.IGNORECASE)
        exp_m = re.search(r"(?:valid\s*(?:till|upto|to)|validity\s*(?:\((?:nt|tr)\))?|expiry|nt|tr)\s*[:=-]?\s*([^\n,;]{6,22})", text, re.IGNORECASE)
        exp_date = _parse_date(exp_m.group(1)) if exp_m else None
        return {
            "meter_type": "driver_license",
            "reading_value": None,
            "unit": None,
            "confidence": 0.9 if name_m else 0.82,
            "vehicle_hint": plate,
            "driver_name": name_m.group(1).strip() if name_m else None,
            "license_no": lic_no,
            "license_expiry_date": exp_date,
            "detected_text": text[:400],
            "warnings": [],
        }

    # 2. Check Expense / Fuel / Toll / Workshop Bill (use word boundaries so 'HOURS 12V' never hits 'rs 12')
    has_bill_signals = exp == "expense_bill" or (
        exp not in {"hour_meter", "odometer", "fuel_gauge"}
        and bool(
            re.search(
                r"\b(?:invoice|bill|receipt|gst|cgst|sgst|total|amount|amt|sale|inr|diesel|petrol|hsd|xtramile|turbojet|unleaded|indianoil|iocl|bharat|bpcl|hpcl|nayara|shell|jio-bp|toll|fastag|service|workshop|spares|litre|liter|vol|qty)\b|\brs\.?(?=\s*\d)|₹",
                low,
            )
            or ("fuel" in low and "%" not in low and "hours" not in low)
        )
    )

    # Extract Money Fields (including petrol bunk thermal slip labels: SALE / AMT / NET PAYABLE)
    total_m = re.search(
        r"(?:grand\s*total|net\s*(?:payable|amount|amt)|total\s*(?:amount|rs|amt|inr)?|bill\s*amount|amount\s*paid|sale\s*(?:amt|amount)?|amt)\s*[:=-]?\s*(?:rs\.?|inr|₹)?\s*(\d[\d,]*\.?\d*)",
        text,
        re.IGNORECASE,
    )
    tax_m = re.search(
        r"(?:gst|tax|vat|cgst|sgst|igst)(?:\s*amount|\s*@?\s*\d+%)?\s*[:=-]?\s*(?:rs\.?|inr|₹)?\s*(\d[\d,]*\.?\d*)",
        text,
        re.IGNORECASE,
    )
    sub_m = re.search(
        r"(?:sub\s*total|taxable\s*(?:value|amount)|base\s*amount)\s*[:=-]?\s*(?:rs\.?|inr|₹)?\s*(\d[\d,]*\.?\d*)",
        text,
        re.IGNORECASE,
    )

    bill_amount = _clean_num(total_m.group(1)) if total_m else None
    if bill_amount is None and has_bill_signals:
        money_hits = [_clean_num(m) for m in re.findall(r"(?:\brs\.?|\binr\b|₹)\s*(\d[\d,]*(?:\.\d{1,2})?)", text, re.IGNORECASE)]
        money_hits = [v for v in money_hits if v is not None and v > 0]
        if money_hits:
            bill_amount = max(money_hits)

    tax_amount = _clean_num(tax_m.group(1)) if tax_m else None
    subtotal_amount = _clean_num(sub_m.group(1)) if sub_m else None

    liters_m = re.search(
        r"(?:qty|volume|vol|liters?|litres?|fuel)\s*[:=-]?\s*(\d+(?:\.\d+)?)\s*(?:l|ltr|ltrs|liters?|litres?)?\b|(\d+(?:\.\d+)?)\s*(?:l|ltr|ltrs|liters?|litres?)\b",
        text,
        re.IGNORECASE,
    )
    fuel_liters = _clean_num(liters_m.group(1) or liters_m.group(2)) if liters_m else None

    rate_l_m = re.search(
        r"(?:rate|price\s*(?:/|per)\s*l(?:iter)?)\s*[:=-]?\s*(?:rs\.?|inr|₹)?\s*(\d+(?:\.\d+)?)",
        text,
        re.IGNORECASE,
    )
    price_per_liter = _clean_num(rate_l_m.group(1)) if rate_l_m else None
    if fuel_liters and bill_amount and not price_per_liter and fuel_liters > 0:
        price_per_liter = round(bill_amount / fuel_liters, 2)

    bill_no_m = re.search(
        r"(?:inv(?:oice)?|bill|receipt|voucher|ref|txn)\s*(?:no|number|#)?\s*[:=-]?\s*([A-Z0-9][A-Z0-9/_-]{2,24})",
        text,
        re.IGNORECASE,
    )
    bill_number = bill_no_m.group(1).strip() if bill_no_m else None

    vendor_name = None
    for brand in ("IndianOil", "IOCL", "Bharat Petroleum", "BPCL", "HPCL", "Hindustan Petroleum", "Shell", "Nayara", "Reliance", "Jio-bp", "NHAI Toll"):
        if brand.lower() in low:
            vendor_name = "IndianOil" if brand == "IOCL" else brand
            break
    if not vendor_name and lines:
        hdr = lines[0]
        if len(hdr) >= 3 and not re.match(r"^[\d\s:/.-]+$", hdr) and not _norm_plate(hdr):
            vendor_name = hdr[:80]

    pay_mode = (
        "UPI" if any(k in low for k in ("upi", "gpay", "phonepe", "paytm", "qr"))
        else ("Card" if any(k in low for k in ("card", "visa", "master", "rupay"))
        else ("Bank Transfer" if any(k in low for k in ("neft", "rtgs", "imps", "bank"))
        else ("FASTag" if "fastag" in low
        else ("Cash" if "cash" in low else None))))
    )

    category_hint = (
        "Fuel" if any(k in low for k in ("diesel", "hsd", "xtramile", "turbojet", "petrol", "fuel", "indianoil", "iocl", "bharat", "hpcl", "shell", "nayara", "reliance", "jio-bp")) or fuel_liters
        else ("Toll" if any(k in low for k in ("toll", "fastag", "nhai", "plaza"))
        else ("Maintenance" if any(k in low for k in ("oil", "filter", "tyre", "tire", "service", "repair", "spare", "workshop", "garage", "puncture"))
        else ("Food" if any(k in low for k in ("food", "hotel", "tea", "meals", "tiffin"))
        else "General")))
    )

    maint_type_hint = (
        "Oil Change" if "oil" in low
        else ("Filter Change" if "filter" in low
        else ("Tyre Service" if ("tyre" in low or "tire" in low or "puncture" in low)
        else ("Full Engine Service" if ("service" in low or "overhaul" in low) else None)))
    )

    # Meter reading (avoid mistaking TRIP A/B, RPM, or battery voltage for total cumulative Hours/ODO)
    # Normalize common LCD glare OCR glitches strictly before hour suffixes (e.g. '911O.5 HOURS', '1 732.5 HRS')
    cleaned_for_hrs = re.sub(r"\b(?:rpm\s*(?:x\s*100)?|trip\s*[ab]?|batt(?:ery)?)\s*[:=-]?\s*\d[\d,]*(?:\.\d+)?\s*v?", " ", text, flags=re.IGNORECASE)
    cleaned_for_hrs = re.sub(r"\b\d+(?:\.\d+)?\s*v\b", " ", cleaned_for_hrs, flags=re.IGNORECASE)
    cleaned_for_hrs = re.sub(
        r"(?<![A-Za-z])(\d)\s+(\d{3,4}(?:\.\d+)?)\s*(?=(?:hrs?|hours?)\b)",
        r"\1\2 ",
        cleaned_for_hrs,
        flags=re.IGNORECASE,
    )
    cleaned_for_hrs = re.sub(
        r"(?<![A-Za-z])([0-9OIS]+(?:\.[0-9OIS]+)?)(?=\s*(?:hrs?|hours?)\b)",
        lambda m: m.group(1).upper().replace("O", "0").replace("I", "1").replace("S", "5"),
        cleaned_for_hrs,
        flags=re.IGNORECASE,
    )
    reading_val: float | None = None
    unit: str | None = None
    meter_type = "unknown"
    hrs_matches = list(
        re.finditer(
            r"(\d[\d,]*(?:\.\d+)?)\s*(?:hrs?|hours?)\b|(?:total\s*hours?|hour\s*meter|hrs?|hm)\s*[:=-]?\s*(\d[\d,]*(?:\.\d+)?)",
            cleaned_for_hrs,
            re.IGNORECASE,
        )
    )
    hrs_vals = [_clean_num(m.group(1) or m.group(2)) for m in hrs_matches]
    hrs_vals = [v for v in hrs_vals if v is not None]
    km_m = re.search(r"(?:odo(?:meter)?|reading|km|kms)\s*[:=-]?\s*(\d[\d,]*(?:\.\d+)?)|(\d[\d,]*(?:\.\d+)?)\s*(?:km|kms|odo)\b", cleaned_for_hrs, re.IGNORECASE)
    fuel_pct_m = re.search(r"fuel\s*(?:level)?\s*[:=-]?\s*(\d{1,3})\s*%", text, re.IGNORECASE)

    if hrs_vals and exp in {"auto", "hour_meter", "vehicle"}:
        reading_val = max(hrs_vals)
        unit = "Hours"
        meter_type = "hour_meter"
    elif km_m and exp in {"auto", "odometer", "expense_bill", "vehicle"}:
        reading_val = _clean_num(km_m.group(1) or km_m.group(2))
        if exp != "expense_bill" and not has_bill_signals:
            unit = "Kilometers"
            meter_type = "odometer"
    elif fuel_pct_m and exp in {"auto", "fuel_gauge"}:
        reading_val = _clean_num(fuel_pct_m.group(1))
        unit = "Percent"
        meter_type = "fuel_gauge"

    next_m = re.search(r"next\s*(?:service|due)?\s*(?:reading|km|hrs?)?\s*[:=-]?\s*(\d[\d,]*(?:\.\d+)?)", text, re.IGNORECASE)
    next_service_reading = _clean_num(next_m.group(1)) if next_m else None

    # Line items summary from bill
    line_items: list[str] = []
    for ln in lines:
        if any(ch.isdigit() for ch in ln) and not re.search(r"\b(?:gstin|date|inv|bill|total|phone|mobile|tel)\b", ln, re.IGNORECASE):
            if 5 <= len(ln) <= 90 and ln != vendor_name:
                line_items.append(ln)
        if len(line_items) >= 6:
            break

    if has_bill_signals and bill_amount is not None:
        meter_type = "expense_bill"
        unit = "INR"
        title = (
            f"Diesel - {vendor_name}" if (category_hint == "Fuel" and vendor_name and "diesel" in low)
            else (f"{category_hint} - {vendor_name}" if vendor_name else f"{category_hint} Bill")
        )
        conf = 0.86 if (vendor_name or bill_date or bill_number or fuel_liters) else 0.76
        return {
            "meter_type": "expense_bill",
            "document_title": title[:120],
            "reading_value": reading_val,
            "unit": "INR",
            "confidence": conf,
            "vehicle_hint": plate,
            "bill_amount": bill_amount,
            "subtotal_amount": subtotal_amount,
            "tax_amount": tax_amount,
            "vendor_name": vendor_name,
            "bill_number": bill_number,
            "bill_date": bill_date,
            "payment_mode": pay_mode or "Cash",
            "category_hint": category_hint,
            "fuel_liters": fuel_liters,
            "price_per_liter": price_per_liter,
            "maintenance_type_hint": maint_type_hint,
            "next_service_reading": next_service_reading,
            "line_items": line_items,
            "detected_text": text[:400],
            "warnings": [],
        }

    if meter_type in {"hour_meter", "odometer", "fuel_gauge"} and reading_val is not None:
        return {
            "meter_type": meter_type,
            "document_title": f"{meter_type.replace('_', ' ').title()} Reading",
            "reading_value": reading_val,
            "unit": unit,
            "confidence": 0.84,
            "vehicle_hint": plate,
            "maintenance_type_hint": maint_type_hint,
            "next_service_reading": next_service_reading,
            "detected_text": text[:400],
            "warnings": [],
        }

    return {
        "meter_type": "unknown",
        "reading_value": None,
        "confidence": 0.25 if text else 0.0,
        "vehicle_hint": plate,
        "detected_text": text[:400],
        "warnings": [],
    }


def is_sufficient_local_ocr(parsed: dict[str, Any], expected_kind: str) -> bool:
    conf = float(parsed.get("confidence") or 0.0)
    mt = str(parsed.get("meter_type") or "unknown")
    if conf < 0.78 or mt == "unknown":
        return False
    exp = (expected_kind or "auto").lower()
    if exp != "auto" and exp != mt and not (exp == "expense_bill" and mt == "expense_bill"):
        return False
    if mt == "expense_bill":
        return parsed.get("bill_amount") is not None
    if mt == "driver_license":
        return bool(parsed.get("license_no"))
    return parsed.get("reading_value") is not None


def merge_and_enrich_ocr(
    vision_parsed: dict[str, Any],
    raw_ocr_hint: str | None,
    expected_kind: str,
    vehicle_hint: str | None,
) -> dict[str, Any]:
    """Combines Vision AI JSON with trained TRAMS regex extraction over detected_text so MAX data is filled."""
    combined_text = "\n".join(
        p for p in [str(vision_parsed.get("detected_text") or ""), str(raw_ocr_hint or "")] if p.strip()
    )
    if not combined_text.strip():
        return vision_parsed

    enriched = parse_trams_ocr_text(combined_text, expected_kind=expected_kind, vehicle_hint=vehicle_hint)
    out = dict(vision_parsed)
    for k, v in enriched.items():
        if v is None or v == "" or v == []:
            continue
        cur = out.get(k)
        if cur is None or cur == "" or cur == [] or (k == "meter_type" and cur == "unknown") or (k == "category_hint" and cur == "General" and v != "General"):
            out[k] = v
    return out
