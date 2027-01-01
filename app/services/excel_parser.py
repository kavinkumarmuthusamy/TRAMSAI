"""Pure-stdlib Excel (.xlsx), CSV, TSV, and HTML-table (.xls) parser and smart mapper for TRAMS.

Zero external pip dependencies (safe on Render and offline):
- Zip-bomb & XML DTD/ENTITY protections for .xlsx archives
- Shared strings (including rich text runs), inline strings, formula results, booleans & serial dates
- Header-row auto-detection, module auto-detection, and fuzzy column-to-TRAMS-field mapping
- Row-level validation & prompt-injection detection
"""
from __future__ import annotations

import base64
import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from difflib import SequenceMatcher
from html.parser import HTMLParser
import io
import re
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

from app.schemas import (
    AiExcelAnalyzeRequest,
    AiExcelAnalyzeResponse,
    AiExcelFieldDef,
    AiExcelParsedRow,
)
from app.security import sanitize_and_detect_injection
from app.services.document_data_extractor import extract_sheets_from_text_or_doc

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 15 * 1024 * 1024
MAX_PREVIEW_ROWS = 100
MAX_CONFIRM_BATCH_ROWS = 50

_BUILTIN_DATE_NUMFMTS = {14, 15, 16, 17, 18, 19, 20, 21, 22, 27, 30, 36, 45, 46, 47, 50, 57}
_CELL_REF_RE = re.compile(r"^([A-Z]+)(\d+)$", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"^(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})$")
_DMY_DATE_RE = re.compile(r"^(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})$")
_MONTH_TXT_RE = re.compile(r"^(\d{1,2})[\s\-/]+([A-Za-z]{3,9})[\s\-/,]+(\d{2,4})$")
_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


@dataclass(frozen=True)
class _FieldSpec:
    key: str
    label: str
    required: bool
    data_type: str  # string | number | integer | date | phone | plate
    aliases: tuple[str, ...]
    weight: int = 1


_MODULE_SPECS: dict[str, tuple[str, str, tuple[_FieldSpec, ...]]] = {
    "expenses": (
        "Expenses",
        "expenses",
        (
            _FieldSpec("expenseDate", "Expense Date", True, "date", ("expense date", "exp date", "date", "bill date", "dt"), 2),
            _FieldSpec("title", "Title", True, "string", ("title", "expense title", "item", "particulars", "purpose", "expense name", "name", "work", "details"), 2),
            _FieldSpec("amount", "Amount (INR)", True, "number", ("amount", "total", "rs", "inr", "cost", "expense amount", "bill amount", "price", "value", "total amount"), 3),
            _FieldSpec("categoryName", "Category", False, "string", ("category", "expense category", "cat", "expense type", "type", "head"), 2),
            _FieldSpec("vehicleNumber", "Vehicle No.", False, "plate", ("vehicle", "vehicle number", "vehicle no", "veh no", "plate", "reg no", "registration", "truck", "tractor", "lorry"), 2),
            _FieldSpec("implementName", "Implement", False, "string", ("implement", "implement name", "implement code", "attachment"), 1),
            _FieldSpec("paymentMode", "Payment Mode", False, "string", ("payment mode", "mode", "pay mode", "paid via", "method", "payment method"), 2),
            _FieldSpec("vendorName", "Vendor", False, "string", ("vendor", "vendor name", "shop", "bunk", "pump", "supplier", "paid to", "store", "dealer"), 2),
            _FieldSpec("billNumber", "Bill No.", False, "string", ("bill no", "bill number", "invoice", "invoice no", "receipt no", "ref no", "bill #"), 2),
            _FieldSpec("description", "Notes", False, "string", ("notes", "description", "remarks", "comment", "note"), 1),
        ),
    ),
    "vehicles": (
        "Vehicles",
        "vehicles",
        (
            _FieldSpec("vehicleNumber", "Vehicle No.", True, "plate", ("vehicle number", "vehicle no", "reg no", "registration no", "registration", "plate", "plate number", "veh no", "number plate"), 4),
            _FieldSpec("categoryName", "Category", False, "string", ("category", "vehicle category", "cat"), 2),
            _FieldSpec("typeName", "Vehicle Type", False, "string", ("vehicle type", "type", "body type", "class"), 2),
            _FieldSpec("brandName", "Brand", True, "string", ("brand", "brand name", "make", "manufacturer", "company"), 3),
            _FieldSpec("modelName", "Model", False, "string", ("model", "model name", "variant"), 3),
            _FieldSpec("fuelName", "Fuel Type", False, "string", ("fuel", "fuel type", "energy"), 3),
            _FieldSpec("currentKilometers", "Meter Reading", False, "number", ("meter", "current km", "current kilometers", "odometer", "reading", "hour meter", "km", "hours", "current reading"), 2),
            _FieldSpec("topSpeed", "Top Speed", False, "number", ("top speed", "speed", "max speed"), 2),
            _FieldSpec("manufacturingYear", "Year", False, "integer", ("year", "mfg year", "manufacturing year", "model year"), 2),
            _FieldSpec("ownershipType", "Ownership", False, "string", ("ownership", "ownership type", "own/rental", "owner type"), 1),
            _FieldSpec("vehicleStatus", "Status", False, "string", ("status", "vehicle status", "state"), 1),
            _FieldSpec("description", "Notes", False, "string", ("notes", "description", "remarks"), 1),
        ),
    ),
    "implements": (
        "Implements",
        "implements",
        (
            _FieldSpec("implementName", "Implement Name", True, "string", ("implement name", "implement", "attachment name", "asset name", "name", "equipment"), 3),
            _FieldSpec("implementCategory", "Implement Category", False, "string", ("implement category", "master", "master type", "implementation master", "category", "implement type", "type"), 4),
            _FieldSpec("compatibleVehicleType", "Compatible Vehicle", False, "string", ("compatible vehicle", "compatible type", "vehicle type", "for vehicle", "fits"), 3),
            _FieldSpec("count", "Quantity / Count", False, "integer", ("count", "qty", "quantity", "nos", "number of items", "units"), 2),
            _FieldSpec("ownershipType", "Ownership", False, "string", ("ownership", "ownership type"), 1),
            _FieldSpec("status", "Status", False, "string", ("status", "state"), 1),
            _FieldSpec("description", "Notes", False, "string", ("notes", "description", "remarks", "specs"), 1),
        ),
    ),
    "clients": (
        "Clients / Customers",
        "settings",
        (
            _FieldSpec("name", "Client Name", True, "string", ("client name", "customer name", "party name", "client", "customer", "name", "full name", "contact name"), 4),
            _FieldSpec("phoneNo", "Mobile No.", True, "phone", ("phone", "mobile", "phone no", "mobile no", "contact", "contact no", "cell", "whatsapp", "phone number", "mobile number"), 3),
            _FieldSpec("email", "Email", False, "string", ("email", "mail", "email id", "email address"), 2),
            _FieldSpec("alternatePhoneNo", "Alternate Phone", False, "phone", ("alternate phone", "alt phone", "alt mobile", "phone 2", "secondary phone"), 2),
            _FieldSpec("address", "Address / Village", False, "string", ("address", "village", "city", "location", "place", "area", "town"), 2),
        ),
    ),
    "drivers": (
        "Drivers / Operators",
        "settings",
        (
            _FieldSpec("name", "Driver Name", True, "string", ("driver name", "operator name", "driver", "staff name", "name", "full name"), 3),
            _FieldSpec("phoneNo", "Mobile No.", True, "phone", ("phone", "mobile", "phone no", "mobile no", "contact", "phone number", "mobile number"), 2),
            _FieldSpec("email", "Email", False, "string", ("email", "mail", "email id"), 1),
            _FieldSpec("licenseNo", "License (DL) No.", False, "string", ("license no", "license number", "licence no", "dl no", "dl number", "driving license", "license", "licence", "dl"), 5),
            _FieldSpec("licenseExpiryDate", "License Expiry", False, "date", ("license expiry", "licence expiry", "dl expiry", "expiry date", "valid till", "valid upto", "expiry"), 4),
            _FieldSpec("experienceYears", "Experience (Yrs)", False, "integer", ("experience", "exp", "experience years", "years experience"), 3),
            _FieldSpec("specialization", "Specialization", False, "string", ("specialization", "vehicle skill", "skill", "expert in"), 3),
            _FieldSpec("address", "Address", False, "string", ("address", "village", "city", "location"), 1),
        ),
    ),
    "rate_cards": (
        "Rate Cards",
        "rate_cards",
        (
            _FieldSpec("vehicleTypeName", "Vehicle Type", False, "string", ("vehicle type", "veh type", "type"), 2),
            _FieldSpec("vehicleNumber", "Vehicle No.", False, "plate", ("vehicle no", "vehicle number", "vehicle", "plate", "reg no"), 2),
            _FieldSpec("implementCategory", "Implement Category", False, "string", ("implement category", "master", "imp category", "implement master"), 3),
            _FieldSpec("implementName", "Implement Name", False, "string", ("implement name", "implement", "implement code", "imp code"), 2),
            _FieldSpec("customerName", "Client (Optional)", False, "string", ("client", "customer", "client name", "customer name", "party"), 1),
            _FieldSpec("unitType", "Unit Type", True, "string", ("unit", "unit type", "billing unit", "basis", "per"), 4),
            _FieldSpec("ratePerUnit", "Rate / Unit (INR)", True, "number", ("rate", "rate per unit", "price", "charge", "tariff", "unit rate", "amount per unit"), 4),
            _FieldSpec("waitingChargePerHour", "Waiting / Hr", False, "number", ("waiting", "waiting charge", "waiting per hour", "waiting rate"), 3),
            _FieldSpec("minUnits", "Min Units", False, "number", ("min units", "minimum units", "min qty"), 2),
            _FieldSpec("description", "Notes", False, "string", ("notes", "description", "remarks", "rate card name", "name"), 1),
        ),
    ),
    "maintenance": (
        "Maintenance Records",
        "maintenance",
        (
            _FieldSpec("vehicleNumber", "Vehicle No.", False, "plate", ("vehicle no", "vehicle number", "vehicle", "plate", "reg no"), 2),
            _FieldSpec("implementName", "Implement", False, "string", ("implement", "implement name", "implement code"), 1),
            _FieldSpec("maintenanceTypeName", "Service Type", True, "string", ("maintenance type", "service type", "service", "maintenance", "work type", "service name"), 5),
            _FieldSpec("serviceDate", "Service Date", True, "date", ("service date", "maintenance date", "date"), 2),
            _FieldSpec("serviceReading", "Service Reading", False, "number", ("service reading", "reading", "odometer", "meter", "km", "hours", "current reading"), 3),
            _FieldSpec("nextServiceReading", "Next Due Reading", False, "number", ("next reading", "next service reading", "next due", "next service", "due reading"), 4),
            _FieldSpec("servicePerformedBy", "Performed By", False, "string", ("performed by", "mechanic", "technician", "done by"), 3),
            _FieldSpec("serviceProviderName", "Workshop / Provider", False, "string", ("workshop", "provider", "service provider", "garage", "service center", "shop"), 3),
            _FieldSpec("description", "Notes", False, "string", ("notes", "description", "remarks"), 1),
        ),
    ),
}

_FILENAME_HINTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("expense", "expens", "selavu", "fuel", "diesel", "bill"), "expenses"),
    (("vehicle", "vehical", "fleet", "tractor", "lorry"), "vehicles"),
    (("implement", "kalappai", "rotavator", "attachment"), "implements"),
    (("driver", "operator", "license", "licence"), "drivers"),
    (("client", "customer", "party"), "clients"),
    (("rate", "tariff", "price"), "rate_cards"),
    (("maint", "service", "oil"), "maintenance"),
)


def _check_safe_xml(data: bytes) -> None:
    head = data[:2048].lower()
    if b"<!doctype" in head or b"<!entity" in head:
        raise ValueError("Spreadsheet XML contains unsafe declarations and was rejected.")


def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters.upper():
        if "A" <= ch <= "Z":
            idx = idx * 26 + (ord(ch) - 64)
    return max(0, idx - 1)


def _excel_serial_to_iso(serial: float) -> str | None:
    if serial < 1 or serial > 80000:
        return None
    base = date(1899, 12, 30)
    try:
        return (base + timedelta(days=int(serial))).isoformat()
    except (OverflowError, ValueError):
        return None


def _parse_date_styles(zf: zipfile.ZipFile) -> set[int]:
    date_style_indices: set[int] = set()
    try:
        raw_styles = zf.read("xl/styles.xml")
    except KeyError:
        return date_style_indices
    _check_safe_xml(raw_styles)
    root = ET.fromstring(raw_styles)
    ns = {"x": root.tag.split("}")[0].strip("{")} if "}" in root.tag else {}
    prefix = f"{{{ns['x']}}}" if ns else ""

    custom_date_fmts: set[int] = set()
    num_fmts = root.find(f"{prefix}numFmts")
    if num_fmts is not None:
        for nf in num_fmts.findall(f"{prefix}numFmt"):
            fmt_id_str = nf.attrib.get("numFmtId", "")
            code = (nf.attrib.get("formatCode") or "").lower()
            code_no_lit = re.sub(r'"[^"]*"|\\.|\[[^\]]*\]', "", code)
            if fmt_id_str.isdigit() and any(ch in code_no_lit for ch in ("y", "d")) and not code_no_lit.startswith("0"):
                custom_date_fmts.add(int(fmt_id_str))

    cell_xfs = root.find(f"{prefix}cellXfs")
    if cell_xfs is not None:
        for idx, xf in enumerate(cell_xfs.findall(f"{prefix}xf")):
            nf_id_s = xf.attrib.get("numFmtId", "")
            if nf_id_s.isdigit():
                nf_id = int(nf_id_s)
                if nf_id in _BUILTIN_DATE_NUMFMTS or nf_id in custom_date_fmts:
                    date_style_indices.add(idx)
    return date_style_indices


def _parse_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    try:
        raw_ss = zf.read("xl/sharedStrings.xml")
    except KeyError:
        return []
    _check_safe_xml(raw_ss)
    root = ET.fromstring(raw_ss)
    tag_ns = root.tag.split("}")[0].strip("{") if "}" in root.tag else ""
    prefix = f"{{{tag_ns}}}" if tag_ns else ""
    strings: list[str] = []
    for si in root.findall(f"{prefix}si"):
        parts = [t.text or "" for t in si.iter(f"{prefix}t")]
        strings.append("".join(parts))
    return strings


def _parse_xlsx_sheets(content: bytes) -> dict[str, list[list[str]]]:
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        total_uncompressed = sum(info.file_size for info in zf.infolist())
        if total_uncompressed > MAX_UNCOMPRESSED_BYTES:
            raise ValueError("Excel file expands beyond the 15 MB safety limit.")

        wb_raw = zf.read("xl/workbook.xml")
        _check_safe_xml(wb_raw)
        wb_root = ET.fromstring(wb_raw)
        wb_ns = wb_root.tag.split("}")[0].strip("{") if "}" in wb_root.tag else ""
        wb_prefix = f"{{{wb_ns}}}" if wb_ns else ""
        rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"

        rels_map: dict[str, str] = {}
        try:
            rels_raw = zf.read("xl/_rels/workbook.xml.rels")
            _check_safe_xml(rels_raw)
            rels_root = ET.fromstring(rels_raw)
            for rel in rels_root:
                rid = rel.attrib.get("Id")
                target = rel.attrib.get("Target", "")
                if rid and target:
                    norm_t = target.lstrip("/")
                    if not norm_t.startswith("xl/"):
                        norm_t = f"xl/{norm_t}"
                    rels_map[rid] = norm_t
        except KeyError:
            pass

        shared_strings = _parse_shared_strings(zf)
        date_styles = _parse_date_styles(zf)
        sheets: dict[str, list[list[str]]] = {}

        sheets_el = wb_root.find(f"{wb_prefix}sheets")
        if sheets_el is None:
            return sheets

        for s_idx, sh in enumerate(sheets_el.findall(f"{wb_prefix}sheet"), start=1):
            name = (sh.attrib.get("name") or f"Sheet{s_idx}").strip()
            rid = sh.attrib.get(f"{{{rel_ns}}}id") or ""
            target = rels_map.get(rid) or f"xl/worksheets/sheet{s_idx}.xml"
            if target not in zf.namelist():
                continue

            ws_raw = zf.read(target)
            _check_safe_xml(ws_raw)
            ws_root = ET.fromstring(ws_raw)
            ws_ns = ws_root.tag.split("}")[0].strip("{") if "}" in ws_root.tag else ""
            ws_p = f"{{{ws_ns}}}" if ws_ns else ""
            sheet_data = ws_root.find(f"{ws_p}sheetData")
            if sheet_data is None:
                sheets[name] = []
                continue

            rows_out: list[list[str]] = []
            max_cols = 0
            for row_el in sheet_data.findall(f"{ws_p}row"):
                if len(rows_out) >= MAX_PREVIEW_ROWS + 15:
                    break
                row_map: dict[int, str] = {}
                next_col = 0
                for c_el in row_el.findall(f"{ws_p}c"):
                    ref = c_el.attrib.get("r", "")
                    m_ref = _CELL_REF_RE.match(ref)
                    col_idx = _col_letters_to_index(m_ref.group(1)) if m_ref else next_col
                    next_col = col_idx + 1
                    c_type = c_el.attrib.get("t", "")
                    style_idx_s = c_el.attrib.get("s", "")
                    val_str = ""

                    if c_type == "inlineStr":
                        val_str = "".join(t.text or "" for t in c_el.iter(f"{ws_p}t"))
                    else:
                        v_el = c_el.find(f"{ws_p}v")
                        raw_v = v_el.text if v_el is not None and v_el.text is not None else ""
                        if c_type == "s" and raw_v.isdigit():
                            ss_i = int(raw_v)
                            val_str = shared_strings[ss_i] if 0 <= ss_i < len(shared_strings) else raw_v
                        elif c_type == "b":
                            val_str = "true" if raw_v == "1" else "false"
                        elif c_type in {"str", "e"}:
                            val_str = raw_v
                        elif raw_v:
                            if style_idx_s.isdigit() and int(style_idx_s) in date_styles:
                                try:
                                    dt_iso = _excel_serial_to_iso(float(raw_v))
                                    val_str = dt_iso or raw_v
                                except ValueError:
                                    val_str = raw_v
                            else:
                                # Clean ".0" floats like 9876543210.0 -> 9876543210
                                if re.match(r"^-?\d+\.0+$", raw_v):
                                    val_str = raw_v.split(".", 1)[0]
                                else:
                                    val_str = raw_v

                    if val_str.strip():
                        row_map[col_idx] = val_str.strip()
                        max_cols = max(max_cols, col_idx + 1)

                if row_map:
                    arr = [row_map.get(ci, "") for ci in range(max_cols)]
                    rows_out.append(arr)

            # Pad rows uniformly
            sheets[name] = [r + [""] * max(0, max_cols - len(r)) for r in rows_out]

        return sheets


class _HtmlTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._cur_row: list[str] | None = None
        self._cur_cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "tr":
            self._cur_row = []
        elif t in {"td", "th"} and self._cur_row is not None:
            self._cur_cell = []

    def handle_data(self, data: str) -> None:
        if self._cur_cell is not None:
            self._cur_cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"td", "th"} and self._cur_cell is not None and self._cur_row is not None:
            self._cur_row.append("".join(self._cur_cell).strip())
            self._cur_cell = None
        elif t == "tr" and self._cur_row is not None:
            if any(c for c in self._cur_row):
                self.rows.append(self._cur_row)
            self._cur_row = None


def _parse_delimited(content: bytes, delimiter_hint: str | None = None) -> list[list[str]]:
    text = None
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = content.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError("Unable to decode CSV/text file encoding.")

    sample = text[:4096]
    delim = delimiter_hint
    if not delim:
        try:
            delim = csv.Sniffer().sniff(sample, delimiters=",\t;|").delimiter
        except csv.Error:
            delim = "\t" if sample.count("\t") > sample.count(",") else ","

    reader = csv.reader(io.StringIO(text), delimiter=delim)
    rows: list[list[str]] = []
    for row in reader:
        if len(rows) >= MAX_PREVIEW_ROWS + 15:
            break
        cleaned = [cell.strip() for cell in row]
        if any(cleaned):
            rows.append(cleaned)
    return rows


def _normalize_header(h: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (h or "").lower()).strip()


def _detect_header_and_rows(matrix: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    if not matrix:
        return [], []
    header_idx = 0
    for idx, row in enumerate(matrix[:10]):
        non_empty = [c for c in row if c.strip()]
        text_like = [c for c in non_empty if re.search(r"[A-Za-z]", c)]
        if len(non_empty) >= 2 and len(text_like) >= 2:
            header_idx = idx
            break

    raw_headers = matrix[header_idx]
    width = max(len(r) for r in matrix[header_idx:])
    headers: list[str] = []
    seen: dict[str, int] = {}
    for i in range(width):
        base = raw_headers[i].strip() if i < len(raw_headers) and raw_headers[i].strip() else f"Column {i + 1}"
        count = seen.get(base.lower(), 0)
        seen[base.lower()] = count + 1
        headers.append(base if count == 0 else f"{base} ({count + 1})")

    data_rows = []
    for r in matrix[header_idx + 1 :]:
        padded = r + [""] * max(0, width - len(r))
        if any(cell.strip() for cell in padded):
            data_rows.append(padded[:width])
    return headers, data_rows


def _score_column_to_field(col_norm: str, spec: _FieldSpec) -> float:
    if not col_norm:
        return 0.0
    best = 0.0
    for alias in spec.aliases:
        al_norm = _normalize_header(alias)
        if col_norm == al_norm:
            return 1.0
        if al_norm in col_norm or col_norm in al_norm:
            best = max(best, 0.86 if len(al_norm) >= 4 else 0.72)
        ratio = SequenceMatcher(None, col_norm, al_norm).ratio()
        if ratio >= 0.80:
            best = max(best, ratio * 0.95)
    return best


def _build_mapping_for_module(columns: list[str], module_key: str) -> tuple[dict[str, str], int]:
    _, _, specs = _MODULE_SPECS[module_key]
    pairs: list[tuple[float, int, str, _FieldSpec]] = []
    for col in columns:
        cn = _normalize_header(col)
        for sp in specs:
            sc = _score_column_to_field(cn, sp)
            if sc >= 0.72:
                pairs.append((sc, sp.weight, col, sp))
    pairs.sort(key=lambda x: (-x[0], -x[1]))

    mapping: dict[str, str] = {}
    used_cols: set[str] = set()
    used_fields: set[str] = set()
    score = 0
    for sc, weight, col, sp in pairs:
        if col in used_cols or sp.key in used_fields:
            continue
        mapping[col] = sp.key
        used_cols.add(col)
        used_fields.add(sp.key)
        score += int(round(sc * weight * 10))
    return mapping, score


def _detect_module(columns: list[str], file_name: str, requested: str | None) -> tuple[str, float, dict[str, str]]:
    req = (requested or "auto").strip().lower()
    if req in _MODULE_SPECS:
        mapping, _ = _build_mapping_for_module(columns, req)
        return req, 1.0, mapping

    best_mod = "expenses"
    best_score = -1
    best_map: dict[str, str] = {}
    fn_low = (file_name or "").lower()

    for mod_key in _MODULE_SPECS:
        mapping, sc = _build_mapping_for_module(columns, mod_key)
        for kws, target in _FILENAME_HINTS:
            if target == mod_key and any(kw in fn_low for kw in kws):
                sc += 18
                break
        if sc > best_score:
            best_score = sc
            best_mod = mod_key
            best_map = mapping

    conf = round(min(0.99, max(0.35, best_score / 95.0)), 2) if best_score > 0 else 0.35
    return best_mod, conf, best_map


def _normalize_date(raw: str) -> str | None:
    s = (raw or "").strip()
    if not s:
        return None
    if re.match(r"^\d{4,5}(\.0+)?$", s):
        return _excel_serial_to_iso(float(s))
    m_iso = _ISO_DATE_RE.match(s)
    if m_iso:
        y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        try:
            return date(y, mo, d).isoformat()
        except ValueError:
            return None
    m_dmy = _DMY_DATE_RE.match(s)
    if m_dmy:
        p1, p2, yr = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        if yr < 100:
            yr += 2000
        # Default to DD/MM/YYYY for Indian business sheets
        day_v, mon_v = (p2, p1) if p2 > 12 else (p1, p2)
        try:
            return date(yr, mon_v, day_v).isoformat()
        except ValueError:
            return None
    m_txt = _MONTH_TXT_RE.match(s)
    if m_txt:
        d = int(m_txt.group(1))
        mo = _MONTH_MAP.get(m_txt.group(2).lower())
        yr = int(m_txt.group(3))
        if yr < 100:
            yr += 2000
        if mo:
            try:
                return date(yr, mo, d).isoformat()
            except ValueError:
                return None
    # Strip trailing time component if ISO-ish datetime
    if " " in s or "T" in s:
        first_part = re.split(r"[T\s]+", s, maxsplit=1)[0]
        if first_part != s:
            return _normalize_date(first_part)
    return None


def _normalize_number(raw: str) -> float | None:
    s = (raw or "").strip()
    if not s:
        return None
    cleaned = re.sub(r"(?:rs\.?|inr|₹|/hr|/km|/day|,|\s+)", "", s, flags=re.IGNORECASE)
    m = re.match(r"^-?\d+(?:\.\d+)?$", cleaned)
    if not m:
        return None
    val = float(cleaned)
    return int(val) if val.is_integer() else round(val, 2)


def _normalize_phone(raw: str) -> str:
    digits = re.sub(r"\D", "", raw or "")
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    return digits


def _normalize_plate(raw: str) -> str:
    s = re.sub(r"\s+", " ", (raw or "").strip()).upper()
    compact = re.sub(r"[^A-Z0-9]", "", s)
    if re.match(r"^(?:[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{3,4}|\d{2}BH\d{4}[A-Z]{1,2})$", compact):
        return compact
    return s


def _map_and_validate_rows(
    module_key: str,
    columns: list[str],
    raw_rows: list[list[str]],
    col_mapping: dict[str, str],
) -> tuple[list[AiExcelParsedRow], bool, list[str]]:
    _, _, specs = _MODULE_SPECS[module_key]
    spec_by_key = {s.key: s for s in specs}
    out_rows: list[AiExcelParsedRow] = []
    injection_found = False
    warnings: list[str] = []

    for row_idx, cells in enumerate(raw_rows[:MAX_PREVIEW_ROWS], start=1):
        raw_dict: dict[str, str] = {}
        mapped: dict[str, Any] = {}
        errs: list[str] = []

        for col_i, col_name in enumerate(columns):
            cell_val = cells[col_i].strip() if col_i < len(cells) else ""
            if cell_val:
                chk = sanitize_and_detect_injection(cell_val, max_chars=400)
                if chk.injection_detected:
                    injection_found = True
                    cell_val = chk.sanitized_text
            raw_dict[col_name] = cell_val

            field_key = col_mapping.get(col_name)
            if not field_key or not cell_val:
                continue
            sp = spec_by_key.get(field_key)
            if sp is None:
                continue

            if sp.data_type == "date":
                dt = _normalize_date(cell_val)
                if dt:
                    mapped[field_key] = dt
                else:
                    errs.append(f"{sp.label}: invalid date '{cell_val}'")
            elif sp.data_type == "number":
                num = _normalize_number(cell_val)
                if num is not None:
                    mapped[field_key] = num
                else:
                    errs.append(f"{sp.label}: invalid number '{cell_val}'")
            elif sp.data_type == "integer":
                num = _normalize_number(cell_val)
                if num is not None:
                    mapped[field_key] = int(round(num))
                else:
                    errs.append(f"{sp.label}: invalid integer '{cell_val}'")
            elif sp.data_type == "phone":
                ph = _normalize_phone(cell_val)
                mapped[field_key] = ph
                if not re.match(r"^[6-9]\d{9}$", ph):
                    errs.append(f"{sp.label}: expected 10-digit Indian mobile")
            elif sp.data_type == "plate":
                mapped[field_key] = _normalize_plate(cell_val)
            else:
                mapped[field_key] = cell_val

        # Module-specific required-field checks
        if module_key == "rate_cards":
            if not any(mapped.get(k) for k in ("vehicleTypeName", "vehicleNumber", "implementCategory", "implementName")):
                errs.append("Provide at least one target: Vehicle Type, Vehicle No., Implement Category, or Implement Name")
            if not mapped.get("unitType"):
                errs.append("Unit Type is required")
            if mapped.get("ratePerUnit") is None or float(mapped.get("ratePerUnit", 0)) <= 0:
                errs.append("Rate / Unit must be > 0")
        elif module_key == "maintenance":
            if not (mapped.get("vehicleNumber") or mapped.get("implementName")):
                errs.append("Vehicle No. or Implement is required")
            if not mapped.get("maintenanceTypeName"):
                errs.append("Service Type is required")
            if not mapped.get("serviceDate"):
                errs.append("Service Date is required")
        else:
            for sp in specs:
                if sp.required and (mapped.get(sp.key) is None or str(mapped.get(sp.key)).strip() == ""):
                    errs.append(f"{sp.label} is required")
            if module_key == "expenses" and mapped.get("amount") is not None and float(mapped["amount"]) <= 0:
                errs.append("Amount must be > 0")

        out_rows.append(
            AiExcelParsedRow(
                row_index=row_idx,
                raw=raw_dict,
                mapped=mapped,
                is_valid=len(errs) == 0,
                errors=errs,
            )
        )

    if len(raw_rows) > MAX_PREVIEW_ROWS:
        warnings.append(f"Showing first {MAX_PREVIEW_ROWS} of {len(raw_rows)} data rows.")
    elif len(raw_rows) > MAX_CONFIRM_BATCH_ROWS:
        warnings.append(f"Up to {MAX_CONFIRM_BATCH_ROWS} rows can be saved per confirmation card.")
    if injection_found:
        warnings.append("Suspicious instruction-like text found in spreadsheet cells and safely neutralized.")

    return out_rows, injection_found, warnings


def analyze_excel_upload(req: AiExcelAnalyzeRequest) -> AiExcelAnalyzeResponse:
    raw_bytes: bytes | None = None
    has_raw_text = bool(req.raw_text and req.raw_text.strip())
    if not has_raw_text:
        try:
            raw_bytes = base64.b64decode(req.file_base64, validate=False)
        except Exception as exc:
            raise ValueError("Invalid base64 file payload.") from exc

        if not raw_bytes:
            raise ValueError("Uploaded file is empty.")
        if len(raw_bytes) > MAX_FILE_BYTES:
            raise ValueError("File must be 5 MB or smaller.")

    ext = "." + (req.file_name.rsplit(".", 1)[-1].lower() if "." in req.file_name else "txt")
    sheets: dict[str, list[list[str]]] = {}
    forced_module: str | None = req.target_module

    if has_raw_text or ext in {".txt", ".md", ".log", ".json", ".docx", ".pdf"}:
        try:
            sheets, forced_module = extract_sheets_from_text_or_doc(
                raw_bytes=raw_bytes,
                raw_text=req.raw_text if has_raw_text else None,
                file_name=req.file_name,
                target_module=req.target_module,
                date_normalizer=_normalize_date,
            )
        except zipfile.BadZipFile as exc:
            raise ValueError("Invalid or corrupted .docx Word document.") from exc
    elif ext == ".xlsx" or (raw_bytes is not None and raw_bytes[:4] == b"PK\x03\x04"):
        try:
            sheets = _parse_xlsx_sheets(raw_bytes or b"")
        except zipfile.BadZipFile as exc:
            raise ValueError("Invalid or corrupted .xlsx Excel file.") from exc
    elif ext == ".xls":
        # Legacy OLE2 binary Excel vs HTML-table .xls export
        if raw_bytes is not None and raw_bytes[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
            raise ValueError("Legacy binary .xls format is not supported directly. Please save as .xlsx or .csv and upload again.")
        if raw_bytes is not None and b"<table" in raw_bytes[:8192].lower():
            parser = _HtmlTableParser()
            parser.feed(raw_bytes.decode("utf-8", errors="ignore"))
            sheets = {"Sheet1": parser.rows}
        else:
            sheets = {"Sheet1": _parse_delimited(raw_bytes or b"")}
    elif ext == ".tsv":
        sheets = {"Sheet1": _parse_delimited(raw_bytes or b"", delimiter_hint="\t")}
    elif ext == ".csv":
        sheets = {"Sheet1": _parse_delimited(raw_bytes or b"")}
    else:
        raise ValueError("Unsupported file type. Upload .xlsx, .csv, .tsv, .txt, .md, .log, .json, .docx, or .pdf.")

    if not sheets:
        raise ValueError("No readable sheets or records found in the uploaded file.")

    sheet_names = list(sheets.keys())
    selected_sheet = req.sheet_name if req.sheet_name in sheets else sheet_names[0]
    matrix = sheets[selected_sheet]
    columns, raw_rows = _detect_header_and_rows(matrix)

    if not columns or not raw_rows:
        raise ValueError(f"Sheet '{selected_sheet}' has no header and data rows to import.")

    module_key, confidence, auto_mapping = _detect_module(columns, req.file_name, forced_module)
    if req.column_mapping:
        valid_keys = {s.key for s in _MODULE_SPECS[module_key][2]}
        col_mapping = {
            col: fk
            for col, fk in req.column_mapping.items()
            if col in columns and fk in valid_keys
        }
    else:
        col_mapping = auto_mapping

    parsed_rows, injection_found, warnings = _map_and_validate_rows(module_key, columns, raw_rows, col_mapping)
    valid_count = sum(1 for r in parsed_rows if r.is_valid)
    invalid_count = len(parsed_rows) - valid_count
    label, menu_key, specs = _MODULE_SPECS[module_key]

    return AiExcelAnalyzeResponse(
        file_name=req.file_name,
        sheets=sheet_names,
        selected_sheet=selected_sheet,
        columns=columns,
        detected_module=module_key,
        module_label=label,
        required_menu_key=menu_key,
        module_confidence=confidence,
        column_mapping=col_mapping,
        available_fields=[
            AiExcelFieldDef(key=s.key, label=s.label, required=s.required, data_type=s.data_type)
            for s in specs
        ],
        rows=parsed_rows,
        total_rows=len(raw_rows),
        valid_rows=valid_count,
        invalid_rows=invalid_count,
        max_confirm_batch=MAX_CONFIRM_BATCH_ROWS,
        injection_detected=injection_found,
        warnings=warnings,
    )
