from __future__ import annotations

from datetime import date
import re
import time

from app.config import Settings
from app.language.normalizer import LanguageAnalysis
from app.schemas import AiChatTurnRequest, AiChatTurnResponse, AiUsageMetrics
from app.services.open_data_apis import (
    convert_currency_open_api,
    decode_vin_open_api,
    extract_vin_candidate,
    fetch_wiki_knowledge_summary,
    get_public_holidays_open_api,
    get_route_distance_and_fuel_estimate,
    get_weather_and_field_advisory,
    list_make_models_open_api,
    lookup_india_pincode,
)

# Avoid intercepting explicit TRAMS database write/read commands unless unambiguously open-data
_DB_WRITE_WORDS = {
    "add", "create", "save", "insert", "podu", "entry", "pannu",
    "update", "edit", "change", "maathu", "delete", "remove", "settle",
    "salary", "bata", "rate card", "invoice", "bill", "expense", "job",
}

_CURRENCY_MAP = {
    "usd": "USD", "dollar": "USD", "dollars": "USD", "$": "USD",
    "eur": "EUR", "euro": "EUR", "euros": "EUR",
    "gbp": "GBP", "pound": "GBP", "pounds": "GBP",
    "inr": "INR", "rs": "INR", "rupee": "INR", "rupees": "INR", "₹": "INR",
    "jpy": "JPY", "yen": "JPY", "sgd": "SGD", "aud": "AUD", "cad": "CAD", "aed": "AED",
}

_WEATHER_KEYWORDS = (
    "weather", "forecast", "temperature", "rain", "mazhai", "malai",
    "vaanilai", "vanilai", "ploughing podalama", "வானிலை", "மழை", "मौसम", "बारिश",
)
_PIN_KEYWORDS = ("pincode", "pin code", "postal code", "பின்கோடு", "पिनकोड")
_HOLIDAY_KEYWORDS = ("holiday", "holidays", "vidumurai", "விடுமுறை", "छुट्टी", "छुट्टियां")
_ROUTE_RE = re.compile(
    r"(?:distance\s+(?:from|between)\s+|route\s+(?:from\s+)?|)([A-Za-z][A-Za-z\s]{1,30}?)\s+(?:to|and|-|->)\s+([A-Za-z][A-Za-z\s]{1,30}?)(?:\s+(?:distance|km|evlo|route|lorry|truck|bus|tractor|car|suv|van|tipper|mileage|diesel|petrol|fuel|cost|trip|time|duration)|\s*[?.!]|$)",
    re.IGNORECASE,
)


def _reply(text: str, source_id: str, lang: LanguageAnalysis, started: float) -> AiChatTurnResponse:
    elapsed = max(1, int((time.perf_counter() - started) * 1000))
    return AiChatTurnResponse(
        status="final_answer",
        reply=text,
        detected_language=lang.detected_language,
        normalized_query_hint=lang.normalized_english_hint,
        citations=[],
        usage=AiUsageMetrics(
            provider_key="open-data",
            model_name=source_id,
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            estimated_cost_usd=0.0,
            latency_ms=elapsed,
        ),
    )


def _has_db_collision(raw_lower: str) -> bool:
    padded = f" {re.sub(r'[^a-z0-9]+', ' ', raw_lower)} "
    return any(f" {w} " in padded for w in _DB_WRITE_WORDS)


async def try_resolve_open_data(
    req: AiChatTurnRequest,
    lang: LanguageAnalysis,
    settings: Settings | None = None,
) -> AiChatTurnResponse | None:
    """Zero-token router for live open-source public APIs (weather, routes, PIN, VIN, wiki, FX, holidays)."""
    if settings is not None and not getattr(settings, "enable_open_data_apis", True):
        return None
    if req.tool_round_outputs or req.media_context:
        return None

    started = time.perf_counter()
    raw = (req.message or "").strip()
    low = raw.lower()
    if len(raw) < 4:
        return None

    default_fuel_price = float(getattr(settings, "default_fuel_price_inr", 94.0) or 94.0)

    # 1. VIN / Chassis decode (17-char ISO 3779)
    vin = extract_vin_candidate(raw)
    if vin and ("vin" in low or "chassis" in low or "decode" in low or len(raw.strip()) == 17):
        data = await decode_vin_open_api(vin)
        if data and data.get("specs"):
            sp = data["specs"]
            lines = [f"**VIN Decoded — `{data['vin']}`** *(Source: {data['source_name']} · 0 LLM Tokens)*\n"]
            label_order = [
                ("make", "Brand / Make"),
                ("model", "Model"),
                ("model_year", "Model Year"),
                ("vehicle_type", "Vehicle Type"),
                ("body_class", "Body Class"),
                ("fuel_type_primary", "Primary Fuel"),
                ("fuel_type_secondary", "Secondary Fuel"),
                ("electrification_level", "Electrification"),
                ("engine_cylinders", "Cylinders"),
                ("displacement_l", "Displacement (L)"),
                ("engine_hp", "Engine HP"),
                ("drive_type", "Drive Type"),
                ("gvwr", "GVWR"),
            ]
            for key, label in label_order:
                if sp.get(key):
                    lines.append(f"- **{label}:** {sp[key]}")
            return _reply("\n".join(lines), "nhtsa-vpic", lang, started)

    # 2. India Post PIN Code lookup
    pin_match = re.search(r"\b(\d{6})\b", raw)
    if any(k in low for k in _PIN_KEYWORDS) or (pin_match and re.search(r"\b(details|area|district|enga|where|post|office|address)\b", low)):
        query_val = pin_match.group(1) if pin_match else re.sub(
            r"\b(pincode|pin\s*code|postal\s*code|for|of|details|find|search|check|enga|irukku|பின்கோடு|पिनकोड)\b",
            " ",
            raw,
            flags=re.IGNORECASE,
        ).strip(" ?.,:-")
        if query_val:
            pin_data = await lookup_india_pincode(query_val)
            if pin_data:
                lines = [
                    f"**India Post Directory — `{pin_data['query']}`** *(Source: {pin_data['source_name']} · 0 LLM Tokens)*\n",
                    f"- **District:** {pin_data.get('district') or '-'} | **State:** {pin_data.get('state') or '-'}",
                ]
                if pin_data.get("division"):
                    lines.append(f"- **Division / Region:** {pin_data['division']} / {pin_data.get('region') or '-'}")
                lines.append(f"\n**Post Offices ({len(pin_data['post_offices'])} of {pin_data['count']}):**")
                for o in pin_data["post_offices"]:
                    lines.append(
                        f"- `{o['pincode']}` — **{o['name']}** ({o.get('branch_type') or '-'}, {o.get('delivery_status') or '-'})"
                    )
                return _reply("\n".join(lines), "india-post", lang, started)

    # 3. Currency conversion (e.g. "250 USD to INR" for imported spares/machinery)
    fx_match = re.search(
        r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(usd|dollars?|eur|euros?|gbp|pounds?|inr|rupees?|rs|jpy|sgd|aud|cad|aed)\s+(?:to|in|into|=)\s*(usd|dollars?|eur|euros?|gbp|pounds?|inr|rupees?|rs|jpy|sgd|aud|cad|aed)\b",
        low,
    )
    if fx_match:
        amt = float(fx_match.group(1).replace(",", ""))
        src_c = _CURRENCY_MAP.get(fx_match.group(2), "")
        dst_c = _CURRENCY_MAP.get(fx_match.group(3), "")
        fx = await convert_currency_open_api(amt, src_c, dst_c)
        if fx:
            text = (
                f"**Currency Conversion** *(Source: {fx['source_name']} · 0 LLM Tokens)*\n\n"
                f"- **{fx['amount']:,.2f} {fx['from_currency']} = {fx['converted_amount']:,.2f} {fx['to_currency']}**\n"
                f"- **Exchange Rate:** 1 {fx['from_currency']} = {fx['unit_rate']} {fx['to_currency']} *(As of {fx['as_of']})*"
            )
            return _reply(text, "frankfurter-ecb", lang, started)

    # 4. Weather & TRAMS Field Suitability Advisory
    if any(k in low for k in _WEATHER_KEYWORDS) and not _has_db_collision(low):
        loc = re.sub(
            r"\b(weather|forecast|temperature|temp|rain|mazhai|malai|varuma|vaanilai|vanilai|today|tomorrow|innaiku|naalaiku|naalai|in|at|for|of|check|show|tell|ploughing|podalama|field|outdoor|work|can|we|run|job|is|வானிலை|மழை|இன்று|நாளை|मौसम|बारिश|आज|कल)\b",
            " ",
            raw,
            flags=re.IGNORECASE,
        ).strip(" ?.,:-")
        if len(loc) >= 2:
            wx = await get_weather_and_field_advisory(loc)
            if wx:
                lines = [
                    f"**Weather & Field Advisory — {wx['location']}** *(Source: {wx['source_name']} · 0 LLM Tokens)*\n",
                    f"- **Now:** {wx['temperature_c']}°C · {wx.get('condition') or 'Mixed'} | Humidity: {wx.get('humidity_pct')}% | Wind: {wx['wind_kmh']} km/h",
                    f"- **TRAMS Fleet / Field Tip:** {wx['field_advisory']}",
                ]
                if wx.get("forecast"):
                    lines.append("\n**3-Day Forecast:**")
                    for d in wx["forecast"]:
                        lines.append(
                            f"- `{d['date']}`: {d['condition']} ({d['temp_min_c']}°C–{d['temp_max_c']}°C) · Rain {d['rain_prob_pct']}% ({d['rain_mm']} mm)"
                        )
                return _reply("\n".join(lines), "open-meteo", lang, started)

    # 5. Route Distance, Driving Time & Fuel Cost Estimator
    has_route_cue = bool(
        re.search(r"\b(distance|route|km|kms|evlo\s+km|travel\s+time|driving\s+time|fuel\s+cost|diesel\s+cost|trip\s+cost)\b", low)
    )
    if has_route_cue and not re.search(r"\b(add|create|save|insert|podu|entry|paid|update|delete|expense|bill)\b", low):
        m = _ROUTE_RE.search(raw)
        if m:
            origin = m.group(1).strip()
            dest = m.group(2).strip()
            mil_m = re.search(r"mileage\s*[:=]?\s*(\d+(?:\.\d+)?)", low)
            price_m = re.search(r"(?:diesel|petrol|fuel|rate|price)\s*[:=]?\s*(\d+(?:\.\d+)?)", low)
            mileage_val = float(mil_m.group(1)) if mil_m else None
            price_val = float(price_m.group(1)) if price_m else default_fuel_price
            veh_hint = next(
                (v for v in ("tractor", "lorry", "truck", "tipper", "bus", "jcb", "van", "pickup", "car", "suv") if v in low),
                None,
            )
            rt = await get_route_distance_and_fuel_estimate(
                origin,
                dest,
                mileage_kmpl=mileage_val,
                fuel_price_inr=price_val,
                vehicle_hint=veh_hint,
            )
            if rt:
                text = (
                    f"**Route Distance & Fuel Estimate** *(Source: {rt['source_name']} · 0 LLM Tokens)*\n\n"
                    f"- **Route:** {rt['origin']} → {rt['destination']}\n"
                    f"- **One-Way Distance:** **{rt['distance_km']} km** (~{rt['duration_text']} drive)\n"
                    f"- **Fuel Assumption:** {rt['assumed_vehicle_label']} @ **{rt['mileage_kmpl']} km/L**, ₹{rt['fuel_price_inr']:.2f}/L\n"
                    f"- **Est. One-Way Fuel:** **{rt['estimated_fuel_liters']} L** ≈ **₹{rt['estimated_fuel_cost_inr']:,.2f}**\n"
                    f"- **Round-Trip ({rt['round_trip_distance_km']} km):** ≈ **₹{rt['round_trip_fuel_cost_inr']:,.2f}**"
                )
                return _reply(text, "osrm-nominatim", lang, started)

    # 6. Public Holidays Calendar (driver shift / double-bata scheduling)
    if any(k in low for k in _HOLIDAY_KEYWORDS) and not _has_db_collision(low):
        yr_m = re.search(r"\b(20\d{2})\b", raw)
        yr = int(yr_m.group(1)) if yr_m else date.today().year
        cc = "US" if " usa" in f" {low}" or " united states" in low else ("GB" if " uk" in f" {low}" else "IN")
        hol = await get_public_holidays_open_api(year=yr, country_code=cc)
        if hol and hol.get("holidays"):
            lines = [
                f"**Public Holidays {hol['year']} ({hol['country_code']})** *(Source: {hol['source_name']} · 0 LLM Tokens)*\n"
            ]
            for h in hol["holidays"][:12]:
                lines.append(f"- `{h['date']}` — **{h['name']}** *({h['type']})*")
            return _reply("\n".join(lines), "nager-date", lang, started)

    # 7. Make / Model Catalog (NHTSA vPIC)
    models_m = re.match(r"^(?:list\s+|show\s+)?([A-Za-z][A-Za-z\s]{1,25}?)\s+(?:vehicle\s+|truck\s+|tractor\s+|car\s+)?models(?:\s+list)?\??$", raw, re.IGNORECASE)
    if models_m and not _has_db_collision(low):
        make_name = models_m.group(1).strip()
        if make_name.lower() not in {"my", "our", "fleet", "active", "all", "vehicle", "tractor"}:
            mm = await list_make_models_open_api(make_name)
            if mm:
                text = (
                    f"**Official Models — {mm['make']}** *(Source: {mm['source_name']} · {mm['total_count']} total · 0 LLM Tokens)*\n\n"
                    + ", ".join(mm["models"])
                )
                return _reply(text, "nhtsa-vpic", lang, started)

    # 8. Machinery / Brand / Technical Encyclopedia ("what is rotavator?", "explain AdBlue")
    wiki_m = re.match(r"^(?:what\s+is\s+(?:a|an|the)?\s*|explain\s+|define\s+|tell\s+me\s+about\s+)([A-Za-z0-9][A-Za-z0-9\s\-]{2,45})\??$", raw, re.IGNORECASE)
    if wiki_m and not _has_db_collision(low):
        topic = wiki_m.group(1).strip()
        if not any(t in topic.lower() for t in ("trams", "my ", "our ", "balance", "status", "total", "report", "profit", "yesterday", "today")):
            wk = await fetch_wiki_knowledge_summary(topic)
            if wk:
                lines = [
                    f"**{wk['title']}** *(Source: {wk['source_name']} · 0 LLM Tokens)*",
                ]
                if wk.get("description"):
                    lines.append(f"*{wk['description']}*")
                lines.append(f"\n{wk['summary']}")
                if wk.get("url"):
                    lines.append(f"\nReference: {wk['url']}")
                return _reply("\n".join(lines), "wikipedia-rest", lang, started)

    return None
