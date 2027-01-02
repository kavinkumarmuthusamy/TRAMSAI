import asyncio
import json
import pytest

from app.config import Settings
from app.providers.base import AiHistoryTurn, AiProviderInterface, AiToolDefinition, AiToolExecutionOutput, ProviderInvocationError, ProviderTurnResult
from app.providers.registry import ProviderRegistry
from app.schemas import AiAssetEnrichRequest, AiUsageMetrics
from app.services.asset_enricher import enrich_asset_specs
from app.services.internet_image_search import (
    build_catalog_image_queries,
    is_clean_catalog_image_url,
    search_catalog_images,
)


def test_is_clean_catalog_image_url_filters_bad_urls() -> None:
    assert is_clean_catalog_image_url("https://example.com/tractors/swaraj-855.jpg")
    assert is_clean_catalog_image_url("https://upload.wikimedia.org/wikipedia/commons/thumb/1/12/Tractor.jpg/800px-Tractor.jpg")

    assert not is_clean_catalog_image_url("http://example.com/photo.jpg")
    assert not is_clean_catalog_image_url("https://localhost/test.png")
    assert not is_clean_catalog_image_url("https://192.168.1.50/test.png")
    assert not is_clean_catalog_image_url("https://example.com/brand-logo.svg")
    assert not is_clean_catalog_image_url("https://example.com/images/site_logo.png")
    assert not is_clean_catalog_image_url("https://image.shutterstock.com/tractor-900.jpg")
    assert not is_clean_catalog_image_url("https://c8.alamy.com/comp/12345.jpg")


def test_build_catalog_image_queries_omits_plate_numbers() -> None:
    veh_queries = build_catalog_image_queries(
        asset_kind="vehicle",
        brand_name="Swaraj",
        model_name="855 FE",
        vehicle_type_name="Tractor",
    )
    assert veh_queries
    assert "Swaraj 855 FE Tractor" in veh_queries[0]
    assert "TN" not in " ".join(veh_queries)

    impl_queries = build_catalog_image_queries(
        asset_kind="implement",
        implement_category="Rotavator",
        implement_name="Gear Drive Rotavator",
    )
    assert impl_queries
    assert "rotavator" in impl_queries[0].lower()


def test_search_catalog_images_parses_and_dedupes_clean_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeResp:
        def __init__(self, status_code: int, text: str = "", json_data: dict | None = None):
            self.status_code = status_code
            self.text = text
            self._json_data = json_data

        def json(self):
            return self._json_data or {}

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, params=None, headers=None):
            if "api.openverse.org" in url:
                return FakeResp(
                    200,
                    json_data={
                        "results": [
                            {"title": "Swaraj 855 FE Tractor", "url": "https://dealer.example.com/swaraj-855-fe.jpg", "source": "flickr"},
                            {"title": "Spring tulips garden flowers", "url": "https://dealer.example.com/tulips-spring.jpg", "source": "flickr"},
                            {"title": "Swaraj 855 FE", "url": "https://image.shutterstock.com/bad-watermark.jpg", "source": "stock"},
                            {"title": "Swaraj 855 logo", "url": "https://dealer.example.com/swaraj-855.svg", "source": "web"},
                        ]
                    },
                )
            if "en.wikipedia.org" in url:
                return FakeResp(
                    200,
                    json_data={
                        "query": {
                            "pages": {
                                "1": {
                                    "title": "Swaraj Tractors 855 FE",
                                    "thumbnail": {
                                        "source": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a1/Swaraj_855.jpg/960px-Swaraj_855.jpg"
                                    }
                                },
                                "2": {
                                    "title": "LOS QUITUS Situacion Geografica",
                                    "thumbnail": {
                                        "source": "https://upload.wikimedia.org/wikipedia/commons/thumb/b/b2/Los_Quitus.jpg/960px-Los_Quitus.jpg"
                                    }
                                }
                            }
                        }
                    },
                )
            return FakeResp(200, json_data={"query": {"pages": {}}})

    monkeypatch.setattr("app.services.internet_image_search.httpx.AsyncClient", FakeAsyncClient)

    urls = asyncio.run(
        search_catalog_images(
            asset_kind="vehicle",
            brand_name="Swaraj",
            model_name="855 FE",
            vehicle_type_name="Tractor",
            limit=4,
        )
    )
    assert "https://dealer.example.com/swaraj-855-fe.jpg" in urls
    assert "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a1/Swaraj_855.jpg/960px-Swaraj_855.jpg" in urls
    assert not any("shutterstock" in u for u in urls)
    assert not any("tulip" in u for u in urls)
    assert not any("Los_Quitus" in u for u in urls)
    assert not any(u.endswith(".svg") for u in urls)


def test_implement_image_search_rejects_flowers_and_unrelated_diagrams(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeResp:
        def __init__(self, status_code: int, text: str = "", json_data: dict | None = None):
            self.status_code = status_code
            self.text = text
            self._json_data = json_data

        def json(self):
            return self._json_data or {}

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, params=None, headers=None):
            if "api.openverse.org" in url:
                return FakeResp(
                    200,
                    json_data={
                        "results": [
                            {"title": "Beautiful Spring Garden Tulips", "url": "https://flowers.example.com/pink-tulips.jpg"},
                            {"title": "Tractor Spring Loaded Cultivator Implement", "url": "https://agri.example.com/tractor-spring-cultivator.jpg"},
                        ]
                    },
                )
            return FakeResp(
                200,
                json_data={
                    "query": {
                        "pages": {
                            "1": {
                                "title": "LOS QUITUS diagram",
                                "thumbnail": {"source": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/1/Quitus.jpg/800px-Quitus.jpg"},
                            }
                        }
                    }
                },
            )

    monkeypatch.setattr("app.services.internet_image_search.httpx.AsyncClient", FakeAsyncClient)

    urls = asyncio.run(
        search_catalog_images(
            asset_kind="implement",
            implement_category="Spring Cultivator",
            implement_name="Spring Cultivator",
            limit=4,
        )
    )
    assert urls == ["https://agri.example.com/tractor-spring-cultivator.jpg"]


def test_build_detected_implement_items_splits_three_distinct_photos() -> None:
    from app.ocr.meter_extractor import _build_detected_implement_items

    items = _build_detected_implement_items(
        raw_items=None,
        per_image_notes=[
            "Blue/red 3-tyne kalappai cultivator",
            "Green/white SV Gear Drive Rotavator",
            "Red spring loaded cultivator implement",
        ],
        image_count=3,
        primary_idx=1,
        default_cat="Rotavator",
        default_name="SV Gear Drive Rotavator",
        default_compat="Tractor",
        default_ownership="Own",
        default_desc="Multiple farm implements",
    )
    assert len(items) == 3
    assert [i.image_index for i in items] == [0, 1, 2]
    assert [i.implement_category for i in items] == ["Kalappai", "Rotavator", "Spring Cultivator"]
    assert all(i.default_count == 1 for i in items)


class _StubProvider(AiProviderInterface):
    supports_vision = True
    supports_tools = True

    def __init__(self, key: str, display: str, payload: dict | None = None, fail_msg: str | None = None):
        self._key = key
        self._display = display
        self._payload = payload
        self._fail_msg = fail_msg

    @property
    def provider_key(self) -> str:
        return self._key

    @property
    def display_name(self) -> str:
        return self._display

    @property
    def model_name(self) -> str:
        return f"{self._key}-model"

    @property
    def is_enabled(self) -> bool:
        return True

    async def complete_chat_turn(
        self,
        *,
        system_prompt: str,
        user_message: str,
        history: list[AiHistoryTurn],
        tools: list[AiToolDefinition],
        tool_round_outputs: list[AiToolExecutionOutput],
    ) -> ProviderTurnResult:
        if self._fail_msg:
            raise ProviderInvocationError(self._fail_msg)
        return ProviderTurnResult(
            reply_text=json.dumps(self._payload or {}),
            usage=AiUsageMetrics(provider_key=self._key, model_name=self.model_name, total_tokens=15),
        )

    async def extract_meter_json(
        self,
        *,
        instruction_prompt: str,
        mime_type: str,
        image_base64: str,
    ) -> tuple[dict, AiUsageMetrics]:
        if self._fail_msg:
            raise ProviderInvocationError(self._fail_msg)
        return (
            dict(self._payload or {}),
            AiUsageMetrics(provider_key=self._key, model_name=self.model_name, total_tokens=15),
        )


def test_multi_ai_suppresses_raw_quota_errors_when_gemini_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    registry = ProviderRegistry(Settings(ALLOW_MOCK_LLM_FOR_TESTS=True))
    registry._providers = {
        "gemini": _StubProvider(
            "gemini",
            "Gemini",
            payload={
                "asset_kind": "vehicle",
                "brand_name": "Swaraj",
                "model_name": "855 FE",
                "vehicle_category_name": "Tractor",
                "vehicle_type_name": "Tractor",
                "fuel_type_name": "Diesel",
                "confidence": 0.92,
            },
        ),
        "openai": _StubProvider(
            "openai",
            "OpenAI (ChatGPT)",
            fail_msg='OpenAI (ChatGPT) returned HTTP 429: {"error": {"message": "You exceeded your current quota"}}',
        ),
        "claude": _StubProvider(
            "claude",
            "Anthropic Claude",
            fail_msg='Claude returned HTTP 400: {"type":"error","error":{"message":"Your credit balance is too low"}}',
        ),
    }

    from app.services.image_selector import ImageSelectionResult

    async def fake_select(**kwargs):
        return ImageSelectionResult(
            urls=[
                "https://catalog.example.com/swaraj-855-fe.jpg",
                "https://catalog.example.com/swaraj-855-side.jpg",
            ],
            best_url="https://catalog.example.com/swaraj-855-fe.jpg",
            verified_by_ai=True,
            selection_summary="AI-verified #1 studio shot",
        )

    monkeypatch.setattr("app.services.asset_enricher.select_best_catalog_images", fake_select)

    res = asyncio.run(
        enrich_asset_specs(
            AiAssetEnrichRequest(query="Swaraj 855 FE Tractor"),
            registry,
            Settings(ALLOW_MOCK_LLM_FOR_TESTS=True, ENABLE_INTERNET_CATALOG_IMAGES=True),
        )
    )

    assert res.brand_name == "Swaraj"
    assert res.model_name == "855 FE"
    assert res.fallback_notice is None
    assert res.catalog_image_url == "https://catalog.example.com/swaraj-855-fe.jpg"
    assert len(res.catalog_image_candidates) == 2


def test_inbuilt_write_parser_extracts_implement_count_and_ownership() -> None:
    from app.language.normalizer import normalize_user_query
    from app.orchestrator.inbuilt_solver import try_resolve_inbuilt
    from app.schemas import AiChatTurnRequest, AiToolDefinition

    tools = [
        AiToolDefinition(name="create_implement", description="create implement", is_write=True, menu_key="implements", required_action="Create")
    ]
    req = AiChatTurnRequest(
        message="add 3 spring kalappai own",
        language="en",
        company_name="Demo Fleet",
        user_display_name="Owner",
        reference_date="2026-12-31",
        permitted_tools=tools,
    )
    res = try_resolve_inbuilt(req, normalize_user_query(req.message, "en", "2026-12-31"), [])
    assert res is not None and res.status == "tool_calls"
    call = res.tool_calls[0]
    assert call.tool_name == "create_implement"
    assert call.arguments["implementCategory"] == "Spring Cultivator"
    assert call.arguments["ownershipType"] == "Own"
    assert call.arguments["count"] == 3

    req2 = AiChatTurnRequest(
        message="2 rotavator rental podu",
        language="tanglish",
        company_name="Demo Fleet",
        user_display_name="Owner",
        reference_date="2026-12-31",
        permitted_tools=tools,
    )
    res2 = try_resolve_inbuilt(req2, normalize_user_query(req2.message, "tanglish", "2026-12-31"), [])
    assert res2 is not None and res2.status == "tool_calls"
    call2 = res2.tool_calls[0]
    assert call2.arguments["implementCategory"] == "Rotavator"
    assert call2.arguments["ownershipType"] == "Rental"
    assert call2.arguments["count"] == 2


def test_implement_standalone_vs_with_vehicle_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    no_veh_q = build_catalog_image_queries(
        asset_kind="implement",
        implement_category="Kalappai",
        implement_name="5 Tyne Duck Foot Cultivator",
        photo_mode="without_vehicle",
    )
    with_veh_q = build_catalog_image_queries(
        asset_kind="implement",
        implement_category="Kalappai",
        implement_name="5 Tyne Duck Foot Cultivator",
        photo_mode="with_vehicle",
    )
    assert "white background" in no_veh_q[0].lower()
    assert "5 tyne" in no_veh_q[0].lower()
    assert "tractor" in with_veh_q[0].lower() and "field" in with_veh_q[0].lower()

    class FakeResp:
        def __init__(self, status_code: int, text: str = "", json_data: dict | None = None):
            self.status_code = status_code
            self.text = text
            self._json_data = json_data

        def json(self):
            return self._json_data or {}

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, params=None, headers=None):
            if "api.openverse.org" in url:
                return FakeResp(
                    200,
                    json_data={
                        "results": [
                            {"title": "5 Tyne Rigid Duck Foot Cultivator White Background Product", "url": "https://5.imimg.com/data5/duck-foot-5-tyne-white.jpg"},
                            {"title": "John Deere tractor pulling reversible plough in field", "url": "https://farm.example.com/john-deere-ploughing.jpg"},
                            {"title": "Tractor pulling 5 tyne cultivator working in field", "url": "https://farm.example.com/tractor-cultivator-field.jpg"},
                        ]
                    },
                )
            return FakeResp(200, json_data={"query": {"pages": {}}})

    monkeypatch.setattr("app.services.internet_image_search.httpx.AsyncClient", FakeAsyncClient)

    standalone = asyncio.run(
        search_catalog_images(
            asset_kind="implement",
            implement_category="Kalappai",
            implement_name="5 Tyne Duck Foot Cultivator",
            photo_mode="without_vehicle",
            limit=4,
        )
    )
    assert standalone[0] == "https://5.imimg.com/data5/duck-foot-5-tyne-white.jpg"
    assert not any("john-deere-ploughing" in u for u in standalone)

    in_field = asyncio.run(
        search_catalog_images(
            asset_kind="implement",
            implement_category="Kalappai",
            implement_name="5 Tyne Duck Foot Cultivator",
            photo_mode="with_vehicle",
            limit=4,
        )
    )
    assert "https://farm.example.com/tractor-cultivator-field.jpg" == in_field[0]


def test_sv_gear_drive_rotavator_uses_serper_when_configured_and_openverse_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    queries = build_catalog_image_queries(
        asset_kind="implement",
        implement_category="Rotavator",
        implement_name="SV Gear Drive Rotavator",
        detail_hint="Green and white SV Gear Drive Rotavator",
        photo_mode="without_vehicle",
    )
    joined_q = " | ".join(queries).lower()
    assert "sv gear drive rotavator" in joined_q
    assert is_clean_catalog_image_url("https://thumb.wikimedia.org/wikipedia/commons/thumb/a/b/Swaraj.jpg/960px-Swaraj.jpg")
    assert is_clean_catalog_image_url("https://live.staticflickr.com/571/21599205722_381af1fcda_b.jpg")
    assert is_clean_catalog_image_url("https://5.imimg.com/data5/sv-green-gear-drive-rotavator.png")

    monkeypatch.setenv("SERPER_API_KEY", "test-serper-key")

    class FakeResp:
        def __init__(self, status_code: int, text: str = "", json_data: dict | None = None):
            self.status_code = status_code
            self.text = text
            self._json_data = json_data

        def json(self):
            return self._json_data or {}

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, headers=None, json=None):
            if "google.serper.dev/images" in url:
                return FakeResp(
                    200,
                    json_data={
                        "images": [
                            {
                                "title": "Green and white SV Gear Drive Rotavator Product",
                                "imageUrl": "https://5.imimg.com/data5/sv-green-gear-drive-rotavator.png",
                                "source": "IndiaMART",
                            },
                            {
                                "title": "Rose Flowers",
                                "imageUrl": "https://flowers.example.com/rose.jpg",
                                "source": "Garden",
                            },
                        ]
                    },
                )
            return FakeResp(404)

        async def get(self, url: str, params=None, headers=None):
            if "api.openverse.org" in url:
                return FakeResp(
                    200,
                    json_data={
                        "results": [
                            {
                                "title": "Shaktiman Hydraulic Side Shift Rotary Tiller",
                                "url": "https://upload.wikimedia.org/wikipedia/commons/3/3d/Shaktiman_Hydraulic_Side_Shift_Rotary_Tiller.png",
                                "source": "wikimedia",
                            }
                        ]
                    },
                )
            return FakeResp(200, json_data={"query": {"pages": {}}})

    monkeypatch.setattr("app.services.internet_image_search.httpx.AsyncClient", FakeAsyncClient)

    urls = asyncio.run(
        search_catalog_images(
            asset_kind="implement",
            implement_category="Rotavator",
            implement_name="SV Gear Drive Rotavator",
            detail_hint="Green and white SV Gear Drive Rotavator",
            photo_mode="without_vehicle",
            limit=4,
        )
    )
    assert urls
    assert urls[0] == "https://5.imimg.com/data5/sv-green-gear-drive-rotavator.png"
    assert not any("rose" in u for u in urls)


def test_without_vehicle_falls_back_to_wikimedia_when_search_engines_down(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeResp:
        def __init__(self, status_code: int, text: str = "", json_data: dict | None = None):
            self.status_code = status_code
            self.text = text
            self._json_data = json_data

        def json(self):
            return self._json_data or {}

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, params=None, headers=None):
            if "commons.wikimedia.org" in url:
                return FakeResp(
                    200,
                    json_data={
                        "query": {
                            "pages": {
                                "1": {
                                    "title": "File:Rotary_tiller_rotavator_product.jpg",
                                    "imageinfo": [
                                        {
                                            "mime": "image/jpeg",
                                            "width": 640,
                                            "height": 480,
                                            "thumburl": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/b/Rotavator.jpg/640px-Rotavator.jpg",
                                        }
                                    ],
                                }
                            }
                        }
                    },
                )
            return FakeResp(503, text="")

    monkeypatch.setattr("app.services.internet_image_search.httpx.AsyncClient", FakeAsyncClient)

    urls = asyncio.run(
        search_catalog_images(
            asset_kind="implement",
            implement_category="Rotavator",
            implement_name="SV Gear Drive Rotavator",
            photo_mode="without_vehicle",
            limit=4,
        )
    )
    assert urls == ["https://upload.wikimedia.org/wikipedia/commons/thumb/a/b/Rotavator.jpg/640px-Rotavator.jpg"]


def test_wikimedia_retries_cirrus_busy_uses_category_and_filters_politicians(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services import internet_image_search as mod

    mod._SEARCH_CACHE.clear()
    mod._OPENVERSE_COOLDOWN_UNTIL = 0.0
    wm_search_calls = 0

    class FakeResp:
        def __init__(self, status_code: int, json_data: dict | None = None):
            self.status_code = status_code
            self._json_data = json_data or {}

        def json(self):
            return self._json_data

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, params=None, headers=None):
            nonlocal wm_search_calls
            params = params or {}
            if "commons.wikimedia.org" in url and params.get("generator") == "search":
                wm_search_calls += 1
                if wm_search_calls == 1:
                    return FakeResp(200, {"error": {"code": "cirrussearch-too-busy-error", "info": "Busy"}})
                return FakeResp(
                    200,
                    {
                        "query": {
                            "pages": {
                                "1": {
                                    "title": "File:Minister Sushma Swaraj in NYC.jpg",
                                    "imageinfo": [{"mime": "image/jpeg", "width": 1000, "height": 800, "thumburl": "https://upload.wikimedia.org/wikipedia/commons/1/11/Sushma.jpg"}],
                                },
                                "2": {
                                    "title": "File:Swaraj 735 FE.jpg",
                                    "imageinfo": [{"mime": "image/jpeg", "width": 960, "height": 720, "thumburl": "https://upload.wikimedia.org/wikipedia/commons/2/22/Swaraj_735_FE.jpg"}],
                                },
                            }
                        }
                    },
                )
            if "commons.wikimedia.org" in url and params.get("generator") == "categorymembers":
                assert params.get("gcmtitle") == "Category:Swaraj tractors"
                return FakeResp(
                    200,
                    {
                        "query": {
                            "pages": {
                                "3": {
                                    "title": "File:Swaraj-855-FE1669626848.png",
                                    "imageinfo": [{"mime": "image/png", "width": 800, "height": 600, "thumburl": "https://upload.wikimedia.org/wikipedia/commons/3/33/Swaraj-855-FE.png"}],
                                },
                                "4": {
                                    "title": "File:Bus stand construction.jpg",
                                    "imageinfo": [{"mime": "image/jpeg", "width": 800, "height": 600, "thumburl": "https://upload.wikimedia.org/wikipedia/commons/4/44/Bus.jpg"}],
                                },
                            }
                        }
                    },
                )
            return FakeResp(429, {})

    monkeypatch.setattr("app.services.internet_image_search.httpx.AsyncClient", FakeAsyncClient)

    urls = asyncio.run(
        search_catalog_images(
            asset_kind="vehicle",
            brand_name="Swaraj",
            model_name="855 FE",
            vehicle_type_name="Tractor",
            limit=4,
        )
    )
    assert wm_search_calls >= 2
    assert urls[0] == "https://upload.wikimedia.org/wikipedia/commons/3/33/Swaraj-855-FE.png"
    assert "https://upload.wikimedia.org/wikipedia/commons/2/22/Swaraj_735_FE.jpg" in urls
    assert not any("Sushma" in u for u in urls)
    assert not any("Bus" in u for u in urls)


def test_historical_year_filtered_without_blocking_flickr_ids() -> None:
    from app.services.internet_image_search import _score_candidate

    anchors = ["rotavator", "rotary tiller", "tiller"]
    assert _score_candidate("File:1946 Fowler-Howard 24 hp rotavator crawler.jpg", anchors, "implement", "without_vehicle", "") == 0
    assert _score_candidate("Rotary tiller compact https://live.staticflickr.com/4921954812/photo.jpg", anchors, "implement", "without_vehicle", "") > 0


def test_signed_wikimedia_proxy_wraps_validates_signature_and_blocks_ssrf(monkeypatch: pytest.MonkeyPatch) -> None:
    from urllib.parse import parse_qs, urlparse
    from fastapi.testclient import TestClient
    from app.main import create_app
    from app.services import internet_image_search as mod

    settings = Settings(
        _env_file=None,
        TRAMSAI_INTERNAL_KEY="proxy-test-secret",
        TRAMSAI_PUBLIC_BASE_URL="https://tramsai.example.com",
        ALLOW_MOCK_LLM_FOR_TESTS=True,
    )
    app = create_app(settings_override=settings)
    client = TestClient(app)

    wm_url = "https://upload.wikimedia.org/wikipedia/commons/4/44/Swaraj-855-FE1669626848.png"
    wrapped = mod.maybe_wrap_catalog_image_url(wm_url)
    assert wrapped.startswith("https://tramsai.example.com/api/v1/catalog-image?url=")
    # Non-Wikimedia CDN URLs are left untouched
    flickr_url = "https://live.staticflickr.com/4921954812/photo.jpg"
    assert mod.maybe_wrap_catalog_image_url(flickr_url) == flickr_url

    qs = parse_qs(urlparse(wrapped).query)
    sig = qs["sig"][0]

    # Bad signature -> 403
    bad_sig = client.get("/api/v1/catalog-image", params={"url": wm_url, "sig": "deadbeef"})
    assert bad_sig.status_code == 403

    # Signed non-Wikimedia / internal host -> 400
    evil_url = "https://127.0.0.1/secret.png"
    evil_sig = mod._sign_proxy_target(evil_url)
    bad_host = client.get("/api/v1/catalog-image", params={"url": evil_url, "sig": evil_sig})
    assert bad_host.status_code == 400

    # Valid signed Wikimedia request streams image bytes with cross-origin headers
    fake_png = b"\x89PNG\r\n\x1a\nfake-bytes"

    class FakeResp:
        status_code = 200
        headers = {"content-type": "image/png"}
        content = fake_png

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str):
            assert url == wm_url
            return FakeResp()

    mod._PROXY_BYTE_CACHE.clear()
    mod._PROXY_CACHE_BYTES = 0
    monkeypatch.setattr("app.services.internet_image_search.httpx.AsyncClient", FakeAsyncClient)

    ok_resp = client.get("/api/v1/catalog-image", params={"url": wm_url, "sig": sig})
    assert ok_resp.status_code == 200
    assert ok_resp.content == fake_png
    assert ok_resp.headers["content-type"] == "image/png"
    assert ok_resp.headers["access-control-allow-origin"] == "*"
    assert ok_resp.headers["cross-origin-resource-policy"] == "cross-origin"

    # Reset proxy base URL so other tests stay isolated
    mod.configure_catalog_image_proxy("", "")


def test_canonical_dedupe_strips_utm_and_collapses_thumb_with_original() -> None:
    from app.services.internet_image_search import _canonical_image_key, _strip_wikimedia_utm

    orig = "https://upload.wikimedia.org/wikipedia/commons/4/44/Swaraj-855-FE1669626848.png?utm_source=openverse"
    thumb = "https://thumb.wikimedia.org/wikipedia/commons/thumb/4/44/Swaraj-855-FE1669626848.png/960px-Swaraj-855-FE1669626848.png"
    assert _strip_wikimedia_utm(orig) == "https://upload.wikimedia.org/wikipedia/commons/4/44/Swaraj-855-FE1669626848.png"
    assert _canonical_image_key(orig) == _canonical_image_key(thumb)


def test_wrong_vehicle_class_and_off_topic_implement_filtering() -> None:
    from app.services.internet_image_search import _has_wrong_vehicle_class, _score_candidate

    assert _has_wrong_vehicle_class("File:Ashok_Leyland_BEST.jpg", "Lorry")
    assert not _has_wrong_vehicle_class("File:Ashok_Leyland_Ecomet_912.jpg", "Lorry")
    assert _has_wrong_vehicle_class("File:Ashok_Leyland_Tipper_Truck.jpg", "Car")
    assert _score_candidate("File:Ashok_Leyland_BEST.jpg", ["ashok", "leyland"], "vehicle", "without_vehicle", "Ashok Leyland", "Lorry") == 0
    assert _score_candidate("File:Ashok_Leyland_Factory.JPG", ["ashok", "leyland"], "vehicle", "without_vehicle", "Ashok Leyland", "Lorry") == 0
    assert _score_candidate("File:Ashok_Leyland_Ecomet_912.jpg", ["ashok", "leyland"], "vehicle", "without_vehicle", "Ashok Leyland", "Lorry") > 0

    # Walk-behind tiller must not hijack Spring Cultivator / Kalappai; headquarters/boat trailer must not hijack Trailer
    cultivator_anchors = ["cultivator", "spring tine", "field cultivator", "grubber", "tyne", "tine"]
    assert _score_candidate("File:HondaTiller.jpg", cultivator_anchors, "implement", "without_vehicle", "Spring Cultivator") == 0
    assert _score_candidate("File:Spring_tine_cultivator.jpg", cultivator_anchors, "implement", "without_vehicle", "Spring Cultivator") > _score_candidate(
        "File:Field_cultivator.jpg", cultivator_anchors, "implement", "without_vehicle", "Spring Cultivator"
    )
    trailer_anchors = ["trailer", "trolley", "tipper", "wagon", "agroliner"]
    assert _score_candidate("File:TIIGER_SD_India_Headquarters.jpg", trailer_anchors, "implement", "without_vehicle", "Trailer") == 0
    assert _score_candidate("File:Boat_Trailer_Empty.jpg", trailer_anchors, "implement", "without_vehicle", "Trailer") == 0
    assert _score_candidate("File:Dump_trailer_with_rock_cargo.jpg", trailer_anchors, "implement", "without_vehicle", "Trailer") > 0

    # Archive/museum B&W photos and handheld/walk-behind tillers must be filtered out
    seeder_anchors = ["seeder", "seed drill", "planter"]
    assert _score_candidate("File:Agriculture,_tractor,_seeder_Fortepan_51254.jpg", seeder_anchors, "implement", "without_vehicle", "Seed Drill") == 0
    assert _score_candidate("File:Seed_Drill_Penn_Farm_History_Center_Texas_2025.jpg", seeder_anchors, "implement", "without_vehicle", "Seed Drill") == 0
    rotavator_anchors = ["rotavator", "rotary tiller", "rototiller", "tiller"]
    assert _score_candidate("File:MotoRotaryTillerKrot.jpg", rotavator_anchors, "implement", "with_vehicle", "Rotavator") == 0
    assert _score_candidate("File:Shaktiman_Hydraulic_Side_Shift_Rotary_Tiller.png", rotavator_anchors, "implement", "without_vehicle", "Rotavator") > 0


def test_car_model_strict_filtering_and_zero_cirrus_wikipedia_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.services import internet_image_search as mod

    mod._SEARCH_CACHE.clear()
    mod._OPENVERSE_COOLDOWN_UNTIL = 0.0

    class FakeResp:
        def __init__(self, status_code: int, json_data: dict | None = None):
            self.status_code = status_code
            self._json_data = json_data or {}

        def json(self):
            return self._json_data

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url: str, params=None, headers=None):
            params = params or {}
            if "api.openverse.org" in url:
                return FakeResp(
                    200,
                    {
                        "results": [
                            {"title": "2009 Tata Indica hatchback", "url": "https://live.staticflickr.com/100/tata_indica_2009.jpg"},
                        ]
                    },
                )
            if "en.wikipedia.org" in url and params.get("prop") == "images":
                return FakeResp(
                    200,
                    {
                        "query": {
                            "pages": {
                                "1": {
                                    "title": "Tata Nexon",
                                    "images": [
                                        {"title": "File:2020 Tata Nexon EV (India) front view.png"},
                                    ],
                                }
                            }
                        }
                    },
                )
            if "commons.wikimedia.org" in url and params.get("titles"):
                return FakeResp(
                    200,
                    {
                        "query": {
                            "pages": {
                                "1": {
                                    "title": "File:2020 Tata Nexon EV (India) front view.png",
                                    "imageinfo": [
                                        {
                                            "mime": "image/png",
                                            "width": 1200,
                                            "height": 800,
                                            "thumburl": "https://thumb.wikimedia.org/wikipedia/commons/thumb/e/ea/2020_Tata_Nexon_EV_%28India%29_front_view.png/960px-2020_Tata_Nexon_EV_%28India%29_front_view.png",
                                        }
                                    ],
                                }
                            }
                        }
                    },
                )
            if "commons.wikimedia.org" in url and params.get("generator") == "prefixsearch":
                return FakeResp(
                    200,
                    {
                        "query": {
                            "pages": {
                                "2": {
                                    "title": "File:2020 Tata Nexon EV (India) front view.png",
                                    "imageinfo": [
                                        {
                                            "mime": "image/png",
                                            "width": 1200,
                                            "height": 800,
                                            "url": "https://upload.wikimedia.org/wikipedia/commons/e/ea/2020_Tata_Nexon_EV_%28India%29_front_view.png?utm_source=test",
                                        }
                                    ],
                                }
                            }
                        }
                    },
                )
            return FakeResp(200, {"query": {"pages": {}}})

    monkeypatch.setattr("app.services.internet_image_search.httpx.AsyncClient", FakeAsyncClient)

    urls = asyncio.run(
        search_catalog_images(
            asset_kind="vehicle",
            brand_name="Tata",
            model_name="Nexon EV",
            vehicle_type_name="Car",
            limit=4,
        )
    )
    assert len(urls) == 1
    assert "Nexon_EV" in urls[0]
    assert "utm_source=" not in urls[0]
    assert not any("indica" in u.lower() for u in urls)
