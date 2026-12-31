from __future__ import annotations

import asyncio
from datetime import date
import re
import time
from typing import Any
from urllib.parse import quote

import httpx

_CACHE_TTL_SECONDS = 900.0  # 15 minutes
_HTTP_HEADERS = {
    "User-Agent": "TRAMS-FleetAI/2.0 (OpenData Integration; +https://github.com/kavinkumarmuthusamy/TRAMSAI)",
    "Accept": "application/json",
}

_TTL_CACHE: dict[str, tuple[float, Any]] = {}

_WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    80: "Light rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with hail",
    99: "Severe thunderstorm with hail",
}

_DEFAULT_MILEAGE_BY_VEHICLE: dict[str, float] = {
    "tractor": 3.5,
    "lorry": 4.5,
    "truck": 4.5,
    "tipper": 3.8,
    "bus": 4.2,
    "jcb": 3.0,
    "excavator": 2.8,
    "backhoe": 3.2,
    "van": 12.0,
    "pickup": 11.0,
    "car": 15.0,
    "suv": 13.0,
    "auto": 25.0,
    "bike": 45.0,
    "scooter": 45.0,
}

_VIN_RE = re.compile(r"\b([A-HJ-NPR-Z0-9]{17})\b", re.IGNORECASE)

_INDIA_FIXED_HOLIDAYS: tuple[tuple[str, str, str], ...] = (
    ("01-01", "New Year's Day", "Restricted / Regional"),
    ("01-14", "Pongal / Makar Sankranti", "Harvest Festival"),
    ("01-26", "Republic Day", "National Holiday"),
    ("05-01", "May Day / Labour Day", "State / Transport Holiday"),
    ("08-15", "Independence Day", "National Holiday"),
    ("10-02", "Gandhi Jayanti", "National Holiday"),
    ("12-25", "Christmas Day", "Gazetted Holiday"),
)


def _cache_get(key: str) -> Any | None:
    entry = _TTL_CACHE.get(key)
    if not entry:
        return None
    expires_at, value = entry
    if time.monotonic() > expires_at:
        _TTL_CACHE.pop(key, None)
        return None
    return value


def _cache_set(key: str, value: Any, ttl_seconds: float = _CACHE_TTL_SECONDS) -> Any:
    if len(_TTL_CACHE) > 300:
        now = time.monotonic()
        stale = [k for k, (exp, _) in _TTL_CACHE.items() if now > exp]
        for k in stale:
            _TTL_CACHE.pop(k, None)
    _TTL_CACHE[key] = (time.monotonic() + ttl_seconds, value)
    return value


def clear_open_data_cache() -> None:
    _TTL_CACHE.clear()


def extract_vin_candidate(text: str | None) -> str | None:
    """Detect a 17-character ISO 3779 VIN/chassis number (contains both letters and digits)."""
    if not text:
        return None
    for m in _VIN_RE.finditer(text):
        cand = m.group(1).upper()
        if any(c.isalpha() for c in cand) and any(c.isdigit() for c in cand):
            return cand
    return None


def list_open_data_sources() -> list[dict[str, str]]:
    """Catalog of integrated zero-API-key open-source / public government APIs."""
    return [
        {
            "source_id": "open-meteo",
            "name": "Open-Meteo Weather & Field Advisory",
            "category": "Weather & Agriculture",
            "auth": "No API Key (Open Source)",
            "benefit": "Live temperature, rain probability, wind & tractor/lorry/outdoor field suitability.",
            "example_prompt": "Gobichettipalayam weather today",
        },
        {
            "source_id": "osrm-nominatim",
            "name": "OpenStreetMap Nominatim + OSRM Routing",
            "category": "Routes & Fuel Cost",
            "auth": "No API Key (Open Source)",
            "benefit": "Road distance (km), driving time, and one-way/round-trip fuel cost estimates.",
            "example_prompt": "Distance from Erode to Coimbatore lorry mileage 4.5",
        },
        {
            "source_id": "india-post",
            "name": "India Post Open PIN Code Directory",
            "category": "Addresses & Onboarding",
            "auth": "No API Key (Public Govt API)",
            "benefit": "Verify district, state, taluk & post offices for customers, drivers, and sites.",
            "example_prompt": "Pincode 638452 details",
        },
        {
            "source_id": "nhtsa-vpic",
            "name": "NHTSA vPIC Vehicle Spec & VIN Decoder",
            "category": "Vehicle Specs",
            "auth": "No API Key (Open Govt API)",
            "benefit": "Decode 17-char VIN/chassis numbers & fetch official make/model catalogs.",
            "example_prompt": "Decode VIN 1HGBH41JXMN109186",
        },
        {
            "source_id": "wikipedia-rest",
            "name": "Wikipedia Open Knowledge & Specs",
            "category": "Machinery Knowledge",
            "auth": "No API Key (Open Source)",
            "benefit": "Verified summaries for brands, tractors, implements, AdBlue, EVs, and rail tech.",
            "example_prompt": "What is a rotavator?",
        },
        {
            "source_id": "frankfurter-ecb",
            "name": "Frankfurter Open Exchange Rates (ECB)",
            "category": "Parts & Finance",
            "auth": "No API Key (Open Source)",
            "benefit": "Convert USD/EUR/GBP quotes into INR for imported spares and machinery.",
            "example_prompt": "250 USD to INR",
        },
        {
            "source_id": "nager-date",
            "name": "Public Holidays Calendar",
            "category": "Crew Scheduling",
            "auth": "No API Key (Open Source)",
            "benefit": "Upcoming public holidays for driver rosters, job scheduling, and holiday bata.",
            "example_prompt": "Public holidays 2026 India",
        },
        {
            "source_id": "wikimedia-catalog",
            "name": "Wikimedia / Bing Brand Image Finder",
            "category": "Asset Photos",
            "auth": "No API Key",
            "benefit": "Fetch clean brand/model reference photos during AI vehicle/implement onboarding.",
            "example_prompt": "Swaraj 855 FE Tractor (in Asset Onboarding modal)",
        },
    ]


def _build_field_suitability(rain_prob: float, precip_mm: float, wind_kmh: float, temp_c: float) -> str:
    notes: list[str] = []
    if rain_prob >= 65 or precip_mm >= 5.0:
        notes.append("Avoid field ploughing/rotavating (heavy rain / mud risk). Cover open lorry cargo & check wiper/brakes.")
    elif rain_prob >= 35 or precip_mm >= 1.5:
        notes.append("Light-to-moderate rain chance: schedule soil/harvest work early & keep tarpaulins ready.")
    else:
        notes.append("Suitable for tractor ploughing, rotavating, harvesting, earthmoving & open haulage.")

    if wind_kmh >= 35:
        notes.append("High wind alert — exercise caution with crane/height jobs and high-load lorries.")
    if temp_c >= 38:
        notes.append("High heat — check engine coolant, tyre pressure, and driver hydration breaks.")
    return " ".join(notes)


async def get_weather_and_field_advisory(location: str, timeout_seconds: float = 4.5) -> dict[str, Any] | None:
    clean_loc = re.sub(r"\s+", " ", (location or "")).strip(" ?.,!")
    if len(clean_loc) < 2:
        return None
    cache_key = f"weather:{clean_loc.lower()}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=2.0),
            follow_redirects=True,
            headers=_HTTP_HEADERS,
        ) as client:
            geo_resp = await client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": clean_loc, "count": 1, "language": "en", "format": "json"},
            )
            if geo_resp.status_code != 200:
                return None
            geo_results = (geo_resp.json() or {}).get("results") or []
            if not geo_results:
                return None
            place = geo_results[0]
            lat = place["latitude"]
            lon = place["longitude"]
            display_name = ", ".join(
                p for p in [place.get("name"), place.get("admin1"), place.get("country")] if p
            )

            fc_resp = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
                    "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max,wind_speed_10m_max",
                    "forecast_days": 3,
                    "timezone": "auto",
                },
            )
            if fc_resp.status_code != 200:
                return None
            fc = fc_resp.json() or {}
            cur = fc.get("current") or {}
            daily = fc.get("daily") or {}

            dates = daily.get("time") or []
            max_t = daily.get("temperature_2m_max") or []
            min_t = daily.get("temperature_2m_min") or []
            rain_p = daily.get("precipitation_probability_max") or []
            rain_sum = daily.get("precipitation_sum") or []
            w_codes = daily.get("weather_code") or []
            wind_max = daily.get("wind_speed_10m_max") or []

            forecast_days: list[dict[str, Any]] = []
            for idx, dt in enumerate(dates[:3]):
                code = int(w_codes[idx]) if idx < len(w_codes) and w_codes[idx] is not None else -1
                forecast_days.append(
                    {
                        "date": str(dt),
                        "condition": _WMO_WEATHER_CODES.get(code, "Mixed conditions"),
                        "temp_min_c": min_t[idx] if idx < len(min_t) else None,
                        "temp_max_c": max_t[idx] if idx < len(max_t) else None,
                        "rain_prob_pct": rain_p[idx] if idx < len(rain_p) else 0,
                        "rain_mm": rain_sum[idx] if idx < len(rain_sum) else 0.0,
                        "max_wind_kmh": wind_max[idx] if idx < len(wind_max) else 0.0,
                    }
                )

            cur_code = int(cur.get("weather_code") if cur.get("weather_code") is not None else -1)
            today_prob = float(forecast_days[0]["rain_prob_pct"] or 0) if forecast_days else 0.0
            today_mm = float(forecast_days[0]["rain_mm"] or 0) if forecast_days else float(cur.get("precipitation") or 0)
            today_wind = float(cur.get("wind_speed_10m") or 0)
            cur_temp = float(cur.get("temperature_2m") or 0)

            payload = {
                "source_id": "open-meteo",
                "source_name": "Open-Meteo",
                "location": display_name,
                "latitude": lat,
                "longitude": lon,
                "temperature_c": cur_temp,
                "humidity_pct": cur.get("relative_humidity_2m"),
                "wind_kmh": today_wind,
                "precipitation_mm": cur.get("precipitation", 0.0),
                "condition": _WMO_WEATHER_CODES.get(cur_code, "Clear / Partly cloudy"),
                "field_advisory": _build_field_suitability(today_prob, today_mm, today_wind, cur_temp),
                "forecast": forecast_days,
            }
            return _cache_set(cache_key, payload, ttl_seconds=600.0)
    except Exception:
        return None


def _default_mileage_for_hint(vehicle_hint: str | None) -> tuple[float, str]:
    low = (vehicle_hint or "").lower()
    for key, kmpl in _DEFAULT_MILEAGE_BY_VEHICLE.items():
        if key in low:
            return kmpl, key.title()
    return 6.0, "Commercial Vehicle"


async def get_route_distance_and_fuel_estimate(
    origin: str,
    destination: str,
    *,
    mileage_kmpl: float | None = None,
    fuel_price_inr: float = 94.0,
    vehicle_hint: str | None = None,
    timeout_seconds: float = 5.0,
) -> dict[str, Any] | None:
    src = re.sub(r"\s+", " ", (origin or "")).strip(" ?.,!")
    dst = re.sub(r"\s+", " ", (destination or "")).strip(" ?.,!")
    if len(src) < 2 or len(dst) < 2 or src.lower() == dst.lower():
        return None

    eff_mileage, veh_label = (
        (float(mileage_kmpl), vehicle_hint.title() if vehicle_hint else "Custom")
        if mileage_kmpl and mileage_kmpl > 0
        else _default_mileage_for_hint(vehicle_hint)
    )
    eff_price = float(fuel_price_inr) if fuel_price_inr and fuel_price_inr > 0 else 94.0

    cache_key = f"route:{src.lower()}:{dst.lower()}:{round(eff_mileage,2)}:{round(eff_price,2)}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=2.0),
            follow_redirects=True,
            headers=_HTTP_HEADERS,
        ) as client:
            async def _geocode(place_name: str) -> tuple[float, float, str] | None:
                resp = await client.get(
                    "https://nominatim.openstreetmap.org/search",
                    params={"q": place_name, "format": "json", "limit": 1},
                )
                if resp.status_code != 200:
                    return None
                rows = resp.json() or []
                if not rows:
                    return None
                top = rows[0]
                return float(top["lon"]), float(top["lat"]), str(top.get("display_name") or place_name)

            orig_geo, dst_geo = await asyncio.gather(_geocode(src), _geocode(dst))
            if not orig_geo or not dst_geo:
                return None

            lon1, lat1, orig_label = orig_geo
            lon2, lat2, dst_label = dst_geo

            route_resp = await client.get(
                f"https://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}",
                params={"overview": "false"},
            )
            if route_resp.status_code != 200:
                return None
            routes = (route_resp.json() or {}).get("routes") or []
            if not routes:
                return None
            dist_km = round(float(routes[0]["distance"]) / 1000.0, 1)
            dur_min = max(1, int(round(float(routes[0]["duration"]) / 60.0)))
            hours, mins = divmod(dur_min, 60)
            dur_text = f"{hours}h {mins}m" if hours else f"{mins}m"

            fuel_liters = round(dist_km / eff_mileage, 2)
            fuel_cost = round(fuel_liters * eff_price, 2)

            payload = {
                "source_id": "osrm-nominatim",
                "source_name": "OpenStreetMap + OSRM",
                "origin": orig_label.split(",", 2)[0].strip() if "," in orig_label else orig_label,
                "destination": dst_label.split(",", 2)[0].strip() if "," in dst_label else dst_label,
                "origin_full": orig_label[:120],
                "destination_full": dst_label[:120],
                "distance_km": dist_km,
                "duration_minutes": dur_min,
                "duration_text": dur_text,
                "assumed_vehicle_label": veh_label,
                "mileage_kmpl": round(eff_mileage, 2),
                "fuel_price_inr": round(eff_price, 2),
                "estimated_fuel_liters": fuel_liters,
                "estimated_fuel_cost_inr": fuel_cost,
                "round_trip_distance_km": round(dist_km * 2, 1),
                "round_trip_fuel_cost_inr": round(fuel_cost * 2, 2),
            }
            return _cache_set(cache_key, payload, ttl_seconds=1800.0)
    except Exception:
        return None


async def lookup_india_pincode(query: str, timeout_seconds: float = 4.5) -> dict[str, Any] | None:
    raw = re.sub(r"\s+", " ", (query or "")).strip(" ?.,!")
    if len(raw) < 3:
        return None

    is_pin = bool(re.fullmatch(r"\d{6}", raw))
    cache_key = f"pin:{raw.lower()}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    endpoint = (
        f"https://api.postalpincode.in/pincode/{raw}"
        if is_pin
        else f"https://api.postalpincode.in/postoffice/{quote(raw)}"
    )
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=2.0),
            follow_redirects=True,
            headers=_HTTP_HEADERS,
        ) as client:
            resp = await client.get(endpoint)
            if resp.status_code != 200:
                return None
            arr = resp.json() or []
            if not arr or str(arr[0].get("Status") or "").lower() != "success":
                return None
            offices = arr[0].get("PostOffice") or []
            if not offices:
                return None
            top = offices[0]
            items = [
                {
                    "name": o.get("Name"),
                    "pincode": o.get("Pincode"),
                    "branch_type": o.get("BranchType"),
                    "delivery_status": o.get("DeliveryStatus"),
                    "district": o.get("District"),
                    "block": o.get("Block"),
                    "state": o.get("State"),
                }
                for o in offices[:8]
            ]
            payload = {
                "source_id": "india-post",
                "source_name": "India Post PIN API",
                "query": raw,
                "district": top.get("District"),
                "state": top.get("State"),
                "division": top.get("Division"),
                "region": top.get("Region"),
                "count": len(offices),
                "post_offices": items,
            }
            return _cache_set(cache_key, payload, ttl_seconds=3600.0)
    except Exception:
        return None


async def decode_vin_open_api(vin: str, timeout_seconds: float = 4.5) -> dict[str, Any] | None:
    clean_vin = extract_vin_candidate(vin)
    if not clean_vin:
        return None
    cache_key = f"vin:{clean_vin}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=2.0),
            follow_redirects=True,
            headers=_HTTP_HEADERS,
        ) as client:
            resp = await client.get(
                f"https://vpic.nhtsa.dot.gov/api/vehicles/DecodeVinValuesExtended/{clean_vin}",
                params={"format": "json"},
            )
            if resp.status_code != 200:
                return None
            results = (resp.json() or {}).get("Results") or []
            if not results:
                return None
            r = results[0]
            field_map = {
                "make": r.get("Make"),
                "model": r.get("Model"),
                "model_year": r.get("ModelYear"),
                "vehicle_type": r.get("VehicleType"),
                "body_class": r.get("BodyClass"),
                "fuel_type_primary": r.get("FuelTypePrimary"),
                "fuel_type_secondary": r.get("FuelTypeSecondary"),
                "electrification_level": r.get("ElectrificationLevel"),
                "engine_cylinders": r.get("EngineCylinders"),
                "displacement_l": r.get("DisplacementL"),
                "engine_hp": r.get("EngineHP"),
                "drive_type": r.get("DriveType"),
                "gvwr": r.get("GVWR"),
                "manufacturer": r.get("Manufacturer"),
            }
            specs = {k: str(v).strip() for k, v in field_map.items() if v and str(v).strip() not in {"", "Not Applicable"}}
            if not specs.get("make") and not specs.get("manufacturer"):
                return None
            payload = {
                "source_id": "nhtsa-vpic",
                "source_name": "NHTSA vPIC",
                "vin": clean_vin,
                "specs": specs,
            }
            return _cache_set(cache_key, payload, ttl_seconds=3600.0)
    except Exception:
        return None


async def list_make_models_open_api(make: str, timeout_seconds: float = 4.5) -> dict[str, Any] | None:
    clean_make = re.sub(r"\s+", " ", (make or "")).strip(" ?.,!")
    if len(clean_make) < 2:
        return None
    cache_key = f"make_models:{clean_make.lower()}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=2.0),
            follow_redirects=True,
            headers=_HTTP_HEADERS,
        ) as client:
            resp = await client.get(
                f"https://vpic.nhtsa.dot.gov/api/vehicles/GetModelsForMake/{quote(clean_make)}",
                params={"format": "json"},
            )
            if resp.status_code != 200:
                return None
            results = (resp.json() or {}).get("Results") or []
            models = sorted({str(row.get("Model_Name") or "").strip() for row in results if row.get("Model_Name")})
            if not models:
                return None
            payload = {
                "source_id": "nhtsa-vpic",
                "source_name": "NHTSA vPIC",
                "make": str(results[0].get("Make_Name") or clean_make).strip(),
                "total_count": len(models),
                "models": models[:24],
            }
            return _cache_set(cache_key, payload, ttl_seconds=3600.0)
    except Exception:
        return None


async def fetch_wiki_knowledge_summary(topic: str, timeout_seconds: float = 4.0) -> dict[str, Any] | None:
    clean_topic = re.sub(r"\s+", " ", (topic or "")).strip(" ?.,!")
    if len(clean_topic) < 2:
        return None
    cache_key = f"wiki:{clean_topic.lower()}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=2.0),
            follow_redirects=True,
            headers=_HTTP_HEADERS,
        ) as client:
            search_resp = await client.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "opensearch",
                    "search": clean_topic,
                    "limit": 1,
                    "namespace": 0,
                    "format": "json",
                },
            )
            title = clean_topic
            if search_resp.status_code == 200:
                arr = search_resp.json()
                if isinstance(arr, list) and len(arr) >= 2 and arr[1]:
                    title = str(arr[1][0])

            sum_resp = await client.get(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(title.replace(' ', '_'))}"
            )
            if sum_resp.status_code != 200:
                return None
            data = sum_resp.json() or {}
            extract = str(data.get("extract") or "").strip()
            if not extract or str(data.get("type") or "").lower() == "disambiguation":
                return None
            payload = {
                "source_id": "wikipedia-rest",
                "source_name": "Wikipedia",
                "title": str(data.get("title") or title),
                "description": str(data.get("description") or "").strip() or None,
                "summary": extract[:520],
                "url": ((data.get("content_urls") or {}).get("desktop") or {}).get("page"),
            }
            return _cache_set(cache_key, payload, ttl_seconds=3600.0)
    except Exception:
        return None


async def convert_currency_open_api(
    amount: float,
    from_currency: str,
    to_currency: str,
    timeout_seconds: float = 4.0,
) -> dict[str, Any] | None:
    src = (from_currency or "").strip().upper()
    dst = (to_currency or "").strip().upper()
    if amount <= 0 or len(src) != 3 or len(dst) != 3 or src == dst:
        return None
    cache_key = f"fx:{src}:{dst}"
    rate_info = _cache_get(cache_key)
    if rate_info is None:
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(timeout_seconds, connect=2.0),
                follow_redirects=True,
                headers=_HTTP_HEADERS,
            ) as client:
                resp = await client.get(
                    "https://api.frankfurter.app/latest",
                    params={"amount": 1, "from": src, "to": dst},
                )
                if resp.status_code != 200:
                    return None
                data = resp.json() or {}
                rate = (data.get("rates") or {}).get(dst)
                if rate is None:
                    return None
                rate_info = _cache_set(
                    cache_key,
                    {"rate": float(rate), "as_of": str(data.get("date") or date.today().isoformat())},
                    ttl_seconds=1800.0,
                )
        except Exception:
            return None

    rate_val = float(rate_info["rate"])
    return {
        "source_id": "frankfurter-ecb",
        "source_name": "Frankfurter (ECB Rates)",
        "amount": round(float(amount), 2),
        "from_currency": src,
        "to_currency": dst,
        "unit_rate": round(rate_val, 4),
        "converted_amount": round(float(amount) * rate_val, 2),
        "as_of": rate_info["as_of"],
    }


async def get_public_holidays_open_api(
    year: int | None = None,
    country_code: str = "IN",
    timeout_seconds: float = 4.0,
) -> dict[str, Any]:
    target_year = int(year) if year and 2000 <= int(year) <= 2100 else date.today().year
    cc = re.sub(r"[^A-Za-z]", "", country_code or "IN").upper()[:2] or "IN"
    cache_key = f"holidays:{target_year}:{cc}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    items: list[dict[str, str]] = []
    source_name = "Nager.Date Public Holidays"
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=2.0),
            follow_redirects=True,
            headers=_HTTP_HEADERS,
        ) as client:
            resp = await client.get(f"https://date.nager.at/api/v3/PublicHolidays/{target_year}/{cc}")
            if resp.status_code == 200 and resp.text.strip():
                rows = resp.json() or []
                for row in rows[:20]:
                    if row.get("date") and row.get("name"):
                        items.append(
                            {
                                "date": str(row["date"]),
                                "name": str(row.get("localName") or row["name"]),
                                "type": ", ".join(row.get("types") or ["Public"]),
                            }
                        )
    except Exception:
        pass

    if not items and cc == "IN":
        source_name = "TRAMS India National Calendar"
        items = [
            {"date": f"{target_year}-{mm_dd}", "name": name, "type": htype}
            for mm_dd, name, htype in _INDIA_FIXED_HOLIDAYS
        ]

    payload = {
        "source_id": "nager-date",
        "source_name": source_name,
        "year": target_year,
        "country_code": cc,
        "count": len(items),
        "holidays": items,
    }
    return _cache_set(cache_key, payload, ttl_seconds=3600.0)
