import asyncio
from fastapi.testclient import TestClient
import pytest

from app.config import Settings
from app.language.normalizer import normalize_user_query
from app.main import create_app
from app.orchestrator.inbuilt_open_data import try_resolve_open_data
from app.schemas import AiChatTurnRequest
from app.services.open_data_apis import (
    clear_open_data_cache,
    convert_currency_open_api,
    decode_vin_open_api,
    extract_vin_candidate,
    fetch_wiki_knowledge_summary,
    get_public_holidays_open_api,
    get_route_distance_and_fuel_estimate,
    get_weather_and_field_advisory,
    list_make_models_open_api,
    list_open_data_sources,
    lookup_india_pincode,
)


class _FakeResp:
    def __init__(self, status_code: int, json_data=None, text: str = ""):
        self.status_code = status_code
        self._json = json_data
        self.text = text or ("" if json_data is None else "ok")

    def json(self):
        return self._json


def _make_fake_client(routes_map: dict):
    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, params=None):
            for substr, resp in routes_map.items():
                if substr in url:
                    return resp(url, params) if callable(resp) else resp
            return _FakeResp(404, {})

    return _FakeAsyncClient


def test_list_open_data_sources_and_vin_extraction() -> None:
    sources = list_open_data_sources()
    ids = {s["source_id"] for s in sources}
    assert {"open-meteo", "osrm-nominatim", "india-post", "nhtsa-vpic", "wikipedia-rest", "frankfurter-ecb", "nager-date", "wikimedia-catalog"}.issubset(ids)
    assert extract_vin_candidate("Decode VIN 1HGBH41JXMN109186 please") == "1HGBH41JXMN109186"
    assert extract_vin_candidate("ABCDEFGHIJKLMNOPQ") is None  # no digits
    assert extract_vin_candidate("12345678901234567") is None  # no letters


def test_open_data_services_with_mocked_http(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_open_data_cache()
    routes = {
        "geocoding-api.open-meteo.com": _FakeResp(
            200,
            {"results": [{"name": "Coimbatore", "admin1": "Tamil Nadu", "country": "India", "latitude": 11.01, "longitude": 76.95}]},
        ),
        "api.open-meteo.com/v1/forecast": _FakeResp(
            200,
            {
                "current": {"temperature_2m": 31.2, "relative_humidity_2m": 74, "precipitation": 0.0, "weather_code": 63, "wind_speed_10m": 16.0},
                "daily": {
                    "time": ["2026-12-31", "2027-01-01"],
                    "weather_code": [63, 1],
                    "temperature_2m_max": [32.0, 31.0],
                    "temperature_2m_min": [22.0, 21.5],
                    "precipitation_sum": [8.4, 0.0],
                    "precipitation_probability_max": [80, 10],
                    "wind_speed_10m_max": [22.0, 14.0],
                },
            },
        ),
        "nominatim.openstreetmap.org": lambda url, params: _FakeResp(
            200,
            [{"lon": "77.71", "lat": "11.34", "display_name": "Erode, Tamil Nadu, India"}]
            if "Erode" in (params or {}).get("q", "")
            else [{"lon": "76.95", "lat": "11.01", "display_name": "Coimbatore, Tamil Nadu, India"}],
        ),
        "router.project-osrm.org": _FakeResp(
            200, {"routes": [{"distance": 100500.0, "duration": 7200.0}]}
        ),
        "api.postalpincode.in": _FakeResp(
            200,
            [
                {
                    "Status": "Success",
                    "PostOffice": [
                        {
                            "Name": "Chennai GPO",
                            "Pincode": "600001",
                            "BranchType": "Head Post Office",
                            "DeliveryStatus": "Delivery",
                            "District": "Chennai",
                            "Block": "Chennai",
                            "State": "Tamil Nadu",
                            "Division": "Chennai City Central",
                            "Region": "Chennai",
                        }
                    ],
                }
            ],
        ),
        "DecodeVinValuesExtended": _FakeResp(
            200,
            {
                "Results": [
                    {
                        "Make": "HONDA",
                        "Model": "Civic",
                        "ModelYear": "2023",
                        "VehicleType": "PASSENGER CAR",
                        "FuelTypePrimary": "Gasoline",
                        "EngineHP": "158",
                        "DisplacementL": "2.0",
                    }
                ]
            },
        ),
        "GetModelsForMake": _FakeResp(
            200,
            {"Results": [{"Make_Name": "JOHN DEERE", "Model_Name": "5050D"}, {"Make_Name": "JOHN DEERE", "Model_Name": "5310"}]},
        ),
        "en.wikipedia.org/w/api.php": _FakeResp(200, ["rotavator", ["Rotary tiller"]]),
        "en.wikipedia.org/api/rest_v1/page/summary": _FakeResp(
            200,
            {
                "title": "Rotary tiller",
                "description": "Motorized soil cultivation machine",
                "extract": "A rotary tiller (rotavator) breaks up and aerates soil using rotating blades.",
                "type": "standard",
                "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Rotary_tiller"}},
            },
        ),
        "api.frankfurter.app": _FakeResp(200, {"date": "2026-12-30", "rates": {"INR": 84.5}}),
        "date.nager.at": _FakeResp(204, text=""),
    }
    monkeypatch.setattr("app.services.open_data_apis.httpx.AsyncClient", _make_fake_client(routes))

    wx = asyncio.run(get_weather_and_field_advisory("Coimbatore"))
    assert wx is not None and wx["location"].startswith("Coimbatore")
    assert "Avoid field ploughing" in wx["field_advisory"]

    rt = asyncio.run(get_route_distance_and_fuel_estimate("Erode", "Coimbatore", mileage_kmpl=5.0, fuel_price_inr=100.0))
    assert rt is not None and rt["distance_km"] == 100.5
    assert rt["estimated_fuel_liters"] == 20.1
    assert rt["estimated_fuel_cost_inr"] == 2010.0

    pin = asyncio.run(lookup_india_pincode("600001"))
    assert pin is not None and pin["district"] == "Chennai"

    vin = asyncio.run(decode_vin_open_api("1HGBH41JXMN109186"))
    assert vin is not None and vin["specs"]["make"] == "HONDA"

    mm = asyncio.run(list_make_models_open_api("John Deere"))
    assert mm is not None and "5050D" in mm["models"]

    wk = asyncio.run(fetch_wiki_knowledge_summary("rotavator"))
    assert wk is not None and wk["title"] == "Rotary tiller"

    fx = asyncio.run(convert_currency_open_api(100, "USD", "INR"))
    assert fx is not None and fx["converted_amount"] == 8450.0

    # 204 from Nager.Date triggers official India fixed holiday calendar fallback
    hol = asyncio.run(get_public_holidays_open_api(2026, "IN"))
    assert hol["count"] >= 5 and any("Republic Day" in h["name"] for h in hol["holidays"])


def test_inbuilt_open_data_router_and_collision_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_wx(loc: str):
        return {
            "source_id": "open-meteo",
            "source_name": "Open-Meteo",
            "location": f"{loc}, India",
            "temperature_c": 29.0,
            "condition": "Clear sky",
            "humidity_pct": 60,
            "wind_kmh": 10.0,
            "field_advisory": "Suitable for tractor ploughing.",
            "forecast": [{"date": "2026-12-31", "condition": "Clear", "temp_min_c": 21, "temp_max_c": 31, "rain_prob_pct": 5, "rain_mm": 0}],
        }

    async def fake_fx(amount: float, src: str, dst: str):
        return {
            "source_id": "frankfurter-ecb",
            "source_name": "Frankfurter (ECB Rates)",
            "amount": amount,
            "from_currency": src,
            "to_currency": dst,
            "unit_rate": 84.5,
            "converted_amount": amount * 84.5,
            "as_of": "2026-12-30",
        }

    monkeypatch.setattr("app.orchestrator.inbuilt_open_data.get_weather_and_field_advisory", fake_wx)
    monkeypatch.setattr("app.orchestrator.inbuilt_open_data.convert_currency_open_api", fake_fx)

    settings = Settings(ALLOW_MOCK_LLM_FOR_TESTS=True, ENABLE_OPEN_DATA_APIS=True)

    # Tanglish weather prompt hits open-data router with 0 tokens
    req_wx = AiChatTurnRequest(
        message="Erode mazhai varuma?",
        language="tanglish",
        company_name="Demo Co",
        user_display_name="User",
        reference_date="2026-12-31",
    )
    res_wx = asyncio.run(try_resolve_open_data(req_wx, normalize_user_query(req_wx.message, "tanglish", "2026-12-31"), settings))
    assert res_wx is not None
    assert res_wx.usage.provider_key == "open-data"
    assert res_wx.usage.total_tokens == 0
    assert "0 LLM Tokens" not in res_wx.reply
    assert "Suitable for tractor ploughing" in res_wx.reply

    # FX conversion prompt hits open-data router
    req_fx = AiChatTurnRequest(
        message="250 USD to INR",
        language="en",
        company_name="Demo Co",
        user_display_name="User",
        reference_date="2026-12-31",
    )
    res_fx = asyncio.run(try_resolve_open_data(req_fx, normalize_user_query(req_fx.message, "en", "2026-12-31"), settings))
    assert res_fx is not None and "21,125.00 INR" in res_fx.reply

    # DB write prompt MUST NOT be hijacked by open-data router
    req_db = AiChatTurnRequest(
        message="add diesel expense 2500 UPI",
        language="en",
        company_name="Demo Co",
        user_display_name="User",
        reference_date="2026-12-31",
    )
    assert asyncio.run(try_resolve_open_data(req_db, normalize_user_query(req_db.message, "en", "2026-12-31"), settings)) is None


def test_open_data_fastapi_endpoints() -> None:
    app = create_app(Settings(TRAMSAI_INTERNAL_KEY="unit-secret", ALLOW_MOCK_LLM_FOR_TESTS=True))
    client = TestClient(app)

    resp = client.get("/api/v1/open-data/catalog", headers={"X-Internal-Service-Token": "unit-secret"})
    assert resp.status_code == 200
    items = resp.json()
    assert len(items) >= 8
    assert any(i["source_id"] == "open-meteo" for i in items)

    hol_resp = client.post(
        "/api/v1/open-data/lookup",
        headers={"X-Internal-Service-Token": "unit-secret"},
        json={"kind": "holidays", "year": 2026, "country_code": "IN"},
    )
    assert hol_resp.status_code == 200
    body = hol_resp.json()
    assert body["found"] is True
    assert body["source_id"] == "nager-date"
