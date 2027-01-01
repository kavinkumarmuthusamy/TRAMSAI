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

        async def get(self, url: str, params=None):
            if "bing.com" in url:
                html_body = (
                    '<a m="{&quot;murl&quot;:&quot;https://dealer.example.com/swaraj-855-fe.jpg&quot;,&quot;t&quot;:&quot;Swaraj 855 FE Tractor&quot;}"></a>'
                    '<a m="{&quot;murl&quot;:&quot;https://dealer.example.com/tulips-spring.jpg&quot;,&quot;t&quot;:&quot;Spring tulips garden flowers&quot;}"></a>'
                    '<a m="{&quot;murl&quot;:&quot;https://image.shutterstock.com/bad-watermark.jpg&quot;,&quot;t&quot;:&quot;Swaraj 855 FE&quot;}"></a>'
                    '<a m="{&quot;murl&quot;:&quot;https://dealer.example.com/swaraj-855.svg&quot;,&quot;t&quot;:&quot;Swaraj 855 logo&quot;}"></a>'
                )
                return FakeResp(200, text=html_body)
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

        async def get(self, url: str, params=None):
            if "bing.com" in url:
                html_body = (
                    '<a m="{&quot;murl&quot;:&quot;https://flowers.example.com/pink-tulips.jpg&quot;,&quot;t&quot;:&quot;Beautiful Spring Garden Tulips&quot;}"></a>'
                    '<a m="{&quot;murl&quot;:&quot;https://agri.example.com/tractor-spring-cultivator.jpg&quot;,&quot;t&quot;:&quot;Tractor Spring Loaded Cultivator Implement&quot;}"></a>'
                )
                return FakeResp(200, text=html_body)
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

    async def fake_search(**kwargs):
        return [
            "https://catalog.example.com/swaraj-855-fe.jpg",
            "https://catalog.example.com/swaraj-855-side.jpg",
        ]

    monkeypatch.setattr("app.services.asset_enricher.search_catalog_images", fake_search)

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

        async def get(self, url: str, params=None):
            if "bing.com" in url:
                html_body = (
                    '<a m="{&quot;murl&quot;:&quot;https://5.imimg.com/data5/duck-foot-5-tyne-white.jpg&quot;,&quot;t&quot;:&quot;5 Tyne Rigid Duck Foot Cultivator White Background Product&quot;}"></a>'
                    '<a m="{&quot;murl&quot;:&quot;https://farm.example.com/john-deere-ploughing.jpg&quot;,&quot;t&quot;:&quot;John Deere tractor pulling reversible plough in field&quot;}"></a>'
                    '<a m="{&quot;murl&quot;:&quot;https://farm.example.com/tractor-cultivator-field.jpg&quot;,&quot;t&quot;:&quot;Tractor pulling 5 tyne cultivator working in field&quot;}"></a>'
                )
                return FakeResp(200, text=html_body)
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


def test_sv_gear_drive_rotavator_preserves_brand_subtype_and_duckduckgo_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    queries = build_catalog_image_queries(
        asset_kind="implement",
        implement_category="Rotavator",
        implement_name="SV Gear Drive Rotavator",
        detail_hint="Green and white SV Gear Drive Rotavator",
        photo_mode="without_vehicle",
    )
    joined_q = " | ".join(queries).lower()
    assert "sv gear drive rotavator" in joined_q
    assert is_clean_catalog_image_url("https://tse2.mm.bing.net/th?id=OIP.test123&pid=Api")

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
            # Simulate Bing blocked (503) — DuckDuckGo MUST rescue the exact SV Gear Drive Rotavator photo!
            if "bing.com" in url:
                return FakeResp(503, text="")
            if url == "https://duckduckgo.com/":
                return FakeResp(200, text='var vqd="4-1234567890";')
            if "duckduckgo.com/i.js" in url:
                return FakeResp(
                    200,
                    json_data={
                        "results": [
                            {
                                "title": "Generic Agricultural Rotavator Machine",
                                "image": "https://generic.example.com/rotavator.jpg",
                                "url": "https://generic.example.com/r",
                            },
                            {
                                "title": "Green and white SV Gear Drive Rotavator Product",
                                "image": "https://5.imimg.com/data5/sv-green-gear-drive-rotavator.png",
                                "url": "https://www.indiamart.com/sv-rotavator",
                            },
                            {
                                "title": "Spring Tulips Flowers",
                                "image": "https://flowers.example.com/tulips.jpg",
                                "url": "https://flowers.example.com",
                            },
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
    assert not any("tulips" in u for u in urls)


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
