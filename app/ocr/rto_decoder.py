from __future__ import annotations

import re
from typing import Any

# Indian State & Union Territory RTO Codes
_INDIAN_STATE_CODES: dict[str, str] = {
    "AN": "Andaman & Nicobar Islands",
    "AP": "Andhra Pradesh",
    "AR": "Arunachal Pradesh",
    "AS": "Assam",
    "BR": "Bihar",
    "CG": "Chhattisgarh",
    "CH": "Chandigarh",
    "DD": "Dadra & Nagar Haveli and Daman & Diu",
    "DL": "Delhi",
    "DN": "Dadra & Nagar Haveli",
    "GA": "Goa",
    "GJ": "Gujarat",
    "HP": "Himachal Pradesh",
    "HR": "Haryana",
    "JH": "Jharkhand",
    "JK": "Jammu & Kashmir",
    "KA": "Karnataka",
    "KL": "Kerala",
    "LA": "Ladakh",
    "LD": "Lakshadweep",
    "MH": "Maharashtra",
    "ML": "Meghalaya",
    "MN": "Manipur",
    "MP": "Madhya Pradesh",
    "MZ": "Mizoram",
    "NL": "Nagaland",
    "OD": "Odisha",
    "OR": "Odisha",
    "PB": "Punjab",
    "PY": "Puducherry",
    "RJ": "Rajasthan",
    "SK": "Sikkim",
    "TG": "Telangana",
    "TN": "Tamil Nadu",
    "TR": "Tripura",
    "TS": "Telangana",
    "UK": "Uttarakhand",
    "UP": "Uttar Pradesh",
    "WB": "West Bengal",
}

# Detailed RTO district / office lookup (focused on TN + major South/Metro hubs)
_RTO_OFFICES: dict[str, str] = {
    "TN01": "Chennai Central",
    "TN02": "Chennai North West (Anna Nagar)",
    "TN03": "Chennai North East (Tondiarpet)",
    "TN04": "Chennai East (Royapuram)",
    "TN05": "Chennai North (Kolathur)",
    "TN06": "Chennai South East (Mandaveli)",
    "TN07": "Chennai South (Thiruvanmiyur)",
    "TN09": "Chennai West (K.K. Nagar)",
    "TN10": "Chennai South West (Virugambakkam)",
    "TN11": "Tambaram",
    "TN12": "Poonamallee",
    "TN13": "Ambattur",
    "TN14": "Sholinganallur",
    "TN15": "Ulundurpet",
    "TN16": "Tindivanam",
    "TN18": "Red Hills",
    "TN19": "Chengalpattu",
    "TN20": "Tiruvallur",
    "TN21": "Kanchipuram",
    "TN22": "Meenambakkam (Chennai Airport)",
    "TN23": "Vellore",
    "TN24": "Krishnagiri",
    "TN25": "Tiruvannamalai",
    "TN28": "Namakkal North",
    "TN29": "Dharmapuri",
    "TN30": "Salem West",
    "TN31": "Cuddalore",
    "TN32": "Villupuram",
    "TN33": "Erode East",
    "TN34": "Tiruchengode",
    "TN36": "Gobichettipalayam",
    "TN37": "Coimbatore South",
    "TN38": "Coimbatore North",
    "TN39": "Tiruppur North",
    "TN40": "Mettupalayam",
    "TN41": "Pollachi",
    "TN42": "Tiruppur South",
    "TN43": "Udhagamandalam (Nilgiris)",
    "TN45": "Tiruchirappalli West",
    "TN46": "Perambalur",
    "TN47": "Karur",
    "TN48": "Srirangam (Trichy)",
    "TN49": "Thanjavur",
    "TN50": "Thiruvarur",
    "TN51": "Nagapattinam",
    "TN52": "Sankagiri",
    "TN54": "Salem East",
    "TN55": "Pudukkottai",
    "TN56": "Perundurai",
    "TN57": "Dindigul",
    "TN58": "Madurai South",
    "TN59": "Madurai North",
    "TN60": "Theni (Periyakulam)",
    "TN61": "Ariyalur",
    "TN63": "Sivaganga",
    "TN64": "Madurai Central",
    "TN65": "Ramanathapuram",
    "TN66": "Coimbatore Central",
    "TN67": "Virudhunagar",
    "TN68": "Kumbakonam",
    "TN69": "Thoothukudi",
    "TN70": "Hosur",
    "TN72": "Tirunelveli",
    "TN73": "Ranipet",
    "TN74": "Nagercoil (Kanyakumari)",
    "TN75": "Marthandam",
    "TN76": "Tenkasi",
    "TN77": "Attur",
    "TN78": "Dharapuram",
    "TN79": "Sankarankovil",
    "TN81": "Tiruchirappalli East",
    "TN82": "Mayiladuthurai",
    "TN83": "Vaniyambadi / Tirupattur",
    "TN84": "Srivilliputhur",
    "TN85": "Kundrathur",
    "TN86": "Erode West",
    "TN87": "Sriperumbudur",
    "TN88": "Namakkal South",
    "TN90": "Salem South",
    "TN91": "Chidambaram",
    "TN92": "Thiruchendur",
    "TN93": "Mettur",
    "TN94": "Palani",
    "TN95": "Sivakasi",
    "TN96": "Kovilpatti",
    "TN97": "Arni",
    "TN99": "Coimbatore West",
    "KA01": "Bengaluru Central (Koramangala)",
    "KA02": "Bengaluru West (Rajajinagar)",
    "KA03": "Bengaluru East (Indiranagar)",
    "KA04": "Bengaluru North (Yeshwanthpur)",
    "KA05": "Bengaluru South (Jayanagar)",
    "KA09": "Mysuru",
    "KA19": "Mangaluru",
    "KL01": "Thiruvananthapuram",
    "KL07": "Ernakulam (Kochi)",
    "KL09": "Palakkad",
    "KL11": "Kozhikode",
    "AP03": "Tirupati",
    "AP16": "Vijayawada",
    "TS09": "Hyderabad Central",
    "MH01": "Mumbai South",
    "MH02": "Mumbai West",
    "MH12": "Pune",
    "DL01": "Delhi North",
}

_PLATE_COLORS = {"white", "yellow", "green", "black", "red", "blue"}


def normalize_fuel_combination(
    raw_fuel: str | None,
    fuel_signals: list[str] | None = None,
    context_text: str | None = None,
    plate_color: str | None = None,
) -> str | None:
    """
    Normalizes individual and joined fuel types:
      Single: 'Electric', 'Diesel', 'Petrol', 'CNG', 'LPG'
      Joined / Dual-Fuel / Hybrid: 'Petrol + CNG', 'Petrol + LPG', 'Petrol + Electric', 'Diesel + Electric', 'Electric + CNG'
    """
    p_color = (plate_color or "").strip().lower()
    joined_signals = " ".join(s.strip() for s in (fuel_signals or []) if isinstance(s, str))
    blob = " ".join(p for p in [raw_fuel or "", joined_signals, context_text or ""] if p).strip().lower()
    raw_low = (raw_fuel or "").strip().lower()

    if not blob and p_color != "green":
        return None

    has_ev = bool(
        re.search(r"\b(?:ev|bev|electric|battery|phev|hybrid\s*ev|e-vehicle|lithium|kwh)\b", blob)
        or "ev " in blob
        or p_color == "green"
    )
    has_diesel = bool(re.search(r"\b(?:diesel|desiel|deisel|hsd|crdi|tdi|bharat\s*stage.*diesel)\b", blob))
    has_petrol = bool(re.search(r"\b(?:petrol|gasoline|mpfi|bs6\s*petrol)\b", blob))
    has_cng = bool(re.search(r"\b(?:cng|compressed\s*natural\s*gas)\b", blob))
    has_lpg = bool(re.search(r"\b(?:lpg|auto\s*lpg|liquefied\s*petroleum)\b", blob))
    has_gas_word = bool(re.search(r"\bgas\b", blob)) and not has_diesel and not has_ev
    has_hybrid = bool(re.search(r"\b(?:hybrid|mild\s*hybrid|strong\s*hybrid|smart\s*hybrid|e:hev)\b", blob))
    has_bifuel = bool(re.search(r"\b(?:bi[\s-]?fuel|dual[\s-]?fuel|flex[\s-]?fuel|joined)\b", blob))

    if has_gas_word and not has_cng and not has_lpg:
        has_cng = True

    # Respect explicit combined strings directly first
    if re.search(r"petrol\s*(?:\+|/|&|and)\s*cng", raw_low) or (has_petrol and has_cng) or (has_bifuel and has_cng):
        return "Petrol + CNG"
    if re.search(r"petrol\s*(?:\+|/|&|and)\s*lpg", raw_low) or (has_petrol and has_lpg) or (has_bifuel and has_lpg):
        return "Petrol + LPG"
    if (
        re.search(r"petrol\s*(?:\+|/|&|and)\s*(?:ev|electric|hybrid)", raw_low)
        or (has_petrol and has_ev)
        or (has_petrol and has_hybrid)
    ):
        return "Petrol + Electric"
    if (
        re.search(r"diesel\s*(?:\+|/|&|and)\s*(?:ev|electric|hybrid)", raw_low)
        or (has_diesel and has_ev and not p_color == "green")
        or (has_diesel and has_hybrid)
    ):
        return "Diesel + Electric"
    if re.search(r"(?:ev|electric)\s*(?:\+|/|&|and)\s*cng", raw_low) or (has_ev and has_cng):
        return "Electric + CNG"

    # Strong Green Plate -> Electric EV (overrides generic text noise unless explicitly Diesel+Electric hybrid)
    if p_color == "green":
        return "Electric"

    # Pure single fuels
    if has_ev and not has_diesel and not has_petrol:
        return "Electric"
    if has_cng and not has_petrol and not has_diesel:
        return "CNG"
    if has_lpg and not has_petrol and not has_diesel:
        return "LPG"
    if has_diesel and not has_petrol:
        return "Diesel"
    if has_petrol:
        return "Petrol"
    if has_hybrid:
        return "Petrol + Electric"

    return None


_DIGIT_CONFUSABLES: dict[str, str] = {
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
}


def fix_indian_plate_ocr_confusables(raw_plate: str | None) -> str | None:
    """Fix glare/blur OCR letter-digit confusables strictly inside numeric slots of Indian plates."""
    if not raw_plate:
        return None
    compact = re.sub(r"[\s\-._]+", "", raw_plate.strip().upper())
    if len(compact) < 6 or len(compact) > 12:
        return compact or None

    # Bharat series: YYBH####XX
    if len(compact) in {9, 10} and compact[2:4] == "BH":
        yr = "".join(_DIGIT_CONFUSABLES.get(c, c) for c in compact[:2])
        num = "".join(_DIGIT_CONFUSABLES.get(c, c) for c in compact[4:8])
        tail = compact[8:]
        if yr.isdigit() and num.isdigit() and tail.isalpha():
            return f"{yr}BH{num}{tail}"

    # Clipped partial plate missing state letters (e.g. '3G AP 437S' -> '36AP4375')
    if compact[0].isdigit() or (compact[0] in _DIGIT_CONFUSABLES and compact[1].isdigit()):
        m_part = re.fullmatch(r"([0-9A-Z]{2})([A-Z]{1,3})([0-9A-Z]{3,4})", compact)
        if m_part:
            d = "".join(_DIGIT_CONFUSABLES.get(c, c) for c in m_part.group(1))
            mid = m_part.group(2)
            tail = "".join(_DIGIT_CONFUSABLES.get(c, c) for c in m_part.group(3))
            if d.isdigit() and mid.isalpha() and tail.isdigit():
                return f"{d}{mid}{tail}"

    # Standard plate: SS DD [L..] NNNN (only coerce digits in district + final number blocks)
    if len(compact) >= 8 and compact[:2].isalpha():
        st = compact[:2]
        rest = compact[2:]
        m_std = re.fullmatch(r"([0-9OQDILSGBZ]{1,2})([A-Z]{0,3})([0-9OQDILSGBZ]{3,4})", rest)
        if m_std:
            dist = "".join(_DIGIT_CONFUSABLES.get(c, c) for c in m_std.group(1))
            series = m_std.group(2)
            num = "".join(_DIGIT_CONFUSABLES.get(c, c) for c in m_std.group(3))
            if dist.isdigit() and num.isdigit():
                return f"{st}{dist}{series}{num}"
    return compact


def decode_indian_plate(
    raw_plate: str | None,
    plate_color: str | None = None,
    fuel_signals: list[str] | None = None,
) -> dict[str, Any]:
    """
    Decodes an Indian registration plate number + optional visual plate color:
      - Normalizes compact plate (`TN36AT4609`, `22BH1234AA`)
      - Extracts Indian State (`Tamil Nadu`), RTO Office (`TN36 -> Gobichettipalayam`), Series (`State` / `BH`)
      - Infers Fuel (`Electric` for green plates), Ownership (`Rental` for black plates), and Commercial status (`Yellow`).
    """
    color = (plate_color or "").strip().lower()
    if color not in _PLATE_COLORS:
        color = "unknown"

    compact = fix_indian_plate_ocr_confusables(raw_plate) or ""
    res: dict[str, Any] = {
        "clean_plate": compact or None,
        "is_complete_plate": False,
        "is_clipped_partial": False,
        "rto_state": None,
        "rto_code": None,
        "rto_office": None,
        "plate_color": None if color == "unknown" else color.title(),
        "plate_series_type": None,
        "inferred_ownership": None,
        "inferred_fuel_from_plate": None,
    }

    if color == "green":
        res["inferred_fuel_from_plate"] = "Electric"
        res["plate_series_type"] = "Green EV Plate (Zero-Emission)"
    elif color == "yellow":
        res["plate_series_type"] = "Yellow Commercial / Transport Plate"
    elif color == "white":
        res["plate_series_type"] = "White Private / Non-Transport Plate"
    elif color == "black":
        res["plate_series_type"] = "Black Commercial Self-Drive Rental"
        res["inferred_ownership"] = "Rental"
    elif color == "red":
        res["plate_series_type"] = "Red Temporary / Dealer Plate"

    # Override fuel inference if green EV signals present
    if fuel_signals:
        joined = " ".join(s.lower() for s in fuel_signals if isinstance(s, str))
        if "green" in joined and ("plate" in joined or "ev" in joined or "number" in joined):
            res["inferred_fuel_from_plate"] = "Electric"
            if not res["plate_color"]:
                res["plate_color"] = "Green"
            if not res["plate_series_type"]:
                res["plate_series_type"] = "Green EV Plate (Zero-Emission)"

    if not compact:
        return res

    # Bharat Series: YYBH####XX
    if re.fullmatch(r"\d{2}BH\d{4}[A-Z]{1,2}", compact):
        res["is_complete_plate"] = True
        res["rto_state"] = "Pan-India (MoRTH)"
        res["rto_code"] = f"{compact[:2]}BH"
        res["rto_office"] = "Bharat (BH) Series"
        if not res["plate_series_type"]:
            res["plate_series_type"] = "Bharat (BH) Pan-India Series"
        return res

    # Standard State Plate: SS DD [L..] NNNN
    m = re.fullmatch(r"([A-Z]{2})(\d{1,2})([A-Z]{0,3})(\d{3,4})", compact)
    if m:
        st_code = m.group(1)
        dist = m.group(2).zfill(2)
        rto_key = f"{st_code}{dist}"
        res["is_complete_plate"] = True
        res["rto_code"] = f"{st_code}-{dist}"
        res["rto_state"] = _INDIAN_STATE_CODES.get(st_code)
        res["rto_office"] = _RTO_OFFICES.get(rto_key) or (f"{st_code}-{dist} RTO" if res["rto_state"] else None)
        if not res["plate_series_type"]:
            res["plate_series_type"] = "Standard State Registration"
        return res

    # Partial plate missing leading state letters (e.g. '36AP4375')
    if re.fullmatch(r"\d{2}[A-Z]{1,3}\d{3,4}", compact):
        res["is_clipped_partial"] = True
        return res

    return res
