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
    assert "Rotavator" in impl_queries[0]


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
                    '<a m="{&quot;murl&quot;:&quot;https://dealer.example.com/swaraj-855-fe.jpg&quot;}"></a>'
                    '<a m="{&quot;murl&quot;:&quot;https://image.shutterstock.com/bad-watermark.jpg&quot;}"></a>'
                    '<a m="{&quot;murl&quot;:&quot;https://dealer.example.com/swaraj-855.svg&quot;}"></a>'
                )
                return FakeResp(200, text=html_body)
            if "en.wikipedia.org" in url:
                return FakeResp(
                    200,
                    json_data={
                        "query": {
                            "pages": {
                                "1": {
                                    "thumbnail": {
                                        "source": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a1/Swaraj_855.jpg/960px-Swaraj_855.jpg"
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
    assert not any(u.endswith(".svg") for u in urls)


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
