import asyncio
import io

from PIL import Image, ImageDraw
import pytest

from app.config import Settings
from app.ocr.asset_cracker import enrich_multi_asset_extraction
from app.ocr.local_bill_ocr import parse_trams_ocr_text
from app.ocr.rto_decoder import decode_indian_plate, fix_indian_plate_ocr_confusables
from app.providers.base import (
    AiHistoryTurn,
    AiProviderInterface,
    AiToolDefinition,
    AiToolExecutionOutput,
    ProviderInvocationError,
    ProviderTurnResult,
)
from app.providers.registry import ProviderRegistry
from app.schemas import AiUsageMetrics
from app.services.image_selector import (
    build_contact_sheet_jpeg,
    dhash_distance,
    inspect_candidate_bytes,
    select_best_catalog_images,
)


def _img_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_studio_cutout(color: tuple[int, int, int] = (200, 30, 30)) -> bytes:
    im = Image.new("RGBA", (640, 480), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    # Asymmetric cab + diagonal boom silhouette so perceptual hash differs from a flat rectangle
    d.polygon([(110, 360), (140, 160), (310, 160), (340, 260), (540, 110), (560, 145), (360, 310), (360, 360)], fill=(*color, 255), outline=(20, 20, 20, 255))
    d.ellipse([120, 300, 230, 410], fill=(30, 30, 30, 255))
    d.ellipse([265, 315, 355, 405], fill=(30, 30, 30, 255))
    return _img_bytes(im, "PNG")


def _make_white_bg_product(color: tuple[int, int, int] = (34, 150, 60)) -> bytes:
    im = Image.new("RGB", (640, 480), (252, 252, 252))
    d = ImageDraw.Draw(im)
    d.rectangle([150, 130, 490, 350], fill=color, outline=(25, 25, 25), width=4)
    for x in range(180, 470, 45):
        d.line([x, 150, x, 330], fill=(240, 240, 240), width=3)
    return _img_bytes(im, "JPEG")


def _make_cluttered_photo() -> bytes:
    im = Image.new("RGB", (640, 480), (90, 110, 80))
    d = ImageDraw.Draw(im)
    for y in range(0, 480, 16):
        for x in range(0, 640, 16):
            d.rectangle([x, y, x + 8, y + 8], fill=(30 + (x % 70), 40 + (y % 60), 25))
    d.rectangle([220, 160, 420, 320], fill=(120, 110, 95))
    return _img_bytes(im, "JPEG")


def test_pixel_inspector_ranks_cutout_and_white_bg_and_rejects_bad_images() -> None:
    cutout_m = inspect_candidate_bytes(
        "https://example.com/swaraj.png",
        _make_studio_cutout((210, 40, 40)),
        asset_kind="vehicle",
        color_hint="red",
    )
    white_m = inspect_candidate_bytes(
        "https://example.com/rotavator.jpg",
        _make_white_bg_product((30, 160, 60)),
        asset_kind="implement",
        photo_mode="without_vehicle",
        color_hint="green",
    )
    cluttered_m = inspect_candidate_bytes(
        "https://example.com/messy.jpg",
        _make_cluttered_photo(),
        asset_kind="implement",
        photo_mode="without_vehicle",
    )
    assert cutout_m is not None and cutout_m.has_transparent_bg and cutout_m.color_bonus >= 5.0
    assert white_m is not None and white_m.has_white_studio_bg and white_m.color_bonus >= 5.0
    assert cluttered_m is not None
    assert white_m.total_cv_score > cluttered_m.total_cv_score

    # Rejects tiny thumbnail, solid blank whiteout, pitch-black, and corrupt bytes
    tiny = _img_bytes(Image.new("RGB", (120, 90), (100, 100, 100)), "JPEG")
    blank = _img_bytes(Image.new("RGB", (640, 480), (255, 255, 255)), "JPEG")
    dark = _img_bytes(Image.new("RGB", (640, 480), (5, 5, 5)), "JPEG")
    assert inspect_candidate_bytes("https://example.com/tiny.jpg", tiny) is None
    assert inspect_candidate_bytes("https://example.com/blank.jpg", blank) is None
    assert inspect_candidate_bytes("https://example.com/dark.jpg", dark) is None
    assert inspect_candidate_bytes("https://example.com/bad.jpg", b"<html>403 Forbidden</html>") is None


def test_dhash_deduplication_and_contact_sheet_generation() -> None:
    raw = _make_white_bg_product((210, 45, 45))
    im_resized = Image.open(io.BytesIO(raw)).resize((480, 360), Image.Resampling.BILINEAR)
    m1 = inspect_candidate_bytes("https://example.com/a.jpg", raw)
    m2 = inspect_candidate_bytes("https://example.com/b.jpg", _img_bytes(im_resized, "JPEG"))
    assert m1 is not None and m2 is not None
    assert dhash_distance(m1.dhash, m2.dhash) <= 6
    sheet_b64 = build_contact_sheet_jpeg([m1, m2])
    assert len(sheet_b64) > 500


class _PickerVisionStub(AiProviderInterface):
    supports_vision = True
    supports_tools = True

    def __init__(self, payload: dict | None = None, fail: bool = False):
        self._payload = payload
        self._fail = fail
        self.calls = 0

    @property
    def provider_key(self) -> str:
        return "gemini"

    @property
    def display_name(self) -> str:
        return "Gemini"

    @property
    def model_name(self) -> str:
        return "gemini-vision-stub"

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
        return ProviderTurnResult(reply_text="{}", usage=AiUsageMetrics(provider_key="gemini", model_name="stub"))

    async def extract_meter_json(
        self,
        *,
        instruction_prompt: str,
        mime_type: str,
        image_base64: str,
        images=None,
    ) -> tuple[dict, AiUsageMetrics]:
        self.calls += 1
        if self._fail:
            raise ProviderInvocationError("HTTP 429 quota exceeded")
        return dict(self._payload or {}), AiUsageMetrics(provider_key="gemini", model_name="gemini-vision-stub", total_tokens=120)


def test_select_best_catalog_images_vision_rerank_and_graceful_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    u1 = "https://img.example.com/cluttered.jpg"
    u2 = "https://img.example.com/exact_product.jpg"
    u3 = "https://img.example.com/wrong_vehicle.jpg"
    fake_bytes = {
        u1: _make_cluttered_photo(),
        u2: _make_white_bg_product((30, 150, 60)),
        u3: _make_studio_cutout((40, 40, 200)),
    }

    async def fake_search(**kwargs):
        return [u1, u2, u3]

    class FakeResp:
        def __init__(self, body: bytes):
            self.status_code = 200
            self.headers = {"content-type": "image/jpeg"}
            self.content = body

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url: str):
            return FakeResp(fake_bytes[url])

    monkeypatch.setattr("app.services.image_selector.search_catalog_images", fake_search)
    monkeypatch.setattr("app.services.image_selector.httpx.AsyncClient", FakeClient)

    # Case 1: Vision AI picks #2 (exact green product), rejects #3 (wrong vehicle) and checks all 3 tiles in 1 call
    stub_ok = _PickerVisionStub(
        payload={
            "best_index": 2,
            "ranked": [
                {"index": 1, "match": False, "score": 10, "reason": "wrong object"},
                {"index": 2, "match": True, "score": 96, "reason": "clean standalone green rotavator"},
                {"index": 3, "match": True, "score": 68, "reason": "field shot"},
            ],
            "summary": "Selected clean green standalone rotavator",
        }
    )
    reg_ok = ProviderRegistry(Settings(_env_file=None, ALLOW_MOCK_LLM_FOR_TESTS=True), extra_providers={"gemini": stub_ok})
    res_ok = asyncio.run(
        select_best_catalog_images(
            asset_kind="implement",
            implement_category="Rotavator",
            implement_name="SV Gear Drive Rotavator",
            photo_mode="without_vehicle",
            registry=reg_ok,
            verify_with_ai=True,
        )
    )
    assert res_ok.verified_by_ai is True
    assert stub_ok.calls == 1
    assert len(res_ok.urls) == 2
    assert u2 == res_ok.urls[0]
    assert u3 not in res_ok.urls
    assert "rotavator" in (res_ok.selection_summary or "").lower()

    # Case 2: Vision AI quota failure degrades cleanly to CV quality ranking
    stub_fail = _PickerVisionStub(fail=True)
    reg_fail = ProviderRegistry(Settings(_env_file=None, ALLOW_MOCK_LLM_FOR_TESTS=True), extra_providers={"gemini": stub_fail})
    res_fb = asyncio.run(
        select_best_catalog_images(
            asset_kind="implement",
            implement_category="Rotavator",
            implement_name="SV Gear Drive Rotavator",
            photo_mode="without_vehicle",
            registry=reg_fail,
            verify_with_ai=True,
        )
    )
    assert res_fb.verified_by_ai is False
    assert len(res_fb.urls) == 3
    assert res_fb.selection_summary and "Visual quality #1" in res_fb.selection_summary


def test_samble_data_analysis_regressions_training_kalappai_tynes_plates_and_lcd() -> None:
    # 1. CRITICAL SAMBLE regression: 'SREE VELA TRAINING' on blue 5-tyne kalappai MUST NOT become Rail/Train!
    blue_kalappai = enrich_multi_asset_extraction(
        {
            "meter_type": "unknown",
            "detected_text": "SREE VELA TRAINING 5 tyne blue rigid cultivator 98427 21444",
            "asset_description_hint": "Blue 5 tyne rigid kalappai cultivator",
        },
        raw_ocr_hint=None,
        expected_kind="auto",
        vehicle_hint=None,
    )
    assert blue_kalappai["detected_asset_kind"] == "implement"
    assert blue_kalappai["implement_category_hint"] == "Kalappai"
    assert "5 Tyne" in (blue_kalappai["implement_name_hint"] or "")
    assert not blue_kalappai.get("vehicle_hint")

    # 2. 9-tyne spring loaded cultivator preserves exact tyne count and ignores workshop phone
    spring_9 = enrich_multi_asset_extraction(
        {
            "meter_type": "implement",
            "detected_text": "SRI VELA ENGINEERING WORKS 098427 21444 9 tyne spring loaded cultivator",
        },
        raw_ocr_hint=None,
        expected_kind="implement",
        vehicle_hint=None,
    )
    assert spring_9["implement_category_hint"] == "Spring Cultivator"
    assert "9 Tyne" in (spring_9["implement_name_hint"] or "")
    assert not spring_9.get("vehicle_hint")

    # 3. Numeric model collisions must NOT trigger on rupee amounts or meter hours
    bill_check = enrich_multi_asset_extraction(
        {"meter_type": "unknown", "detected_text": "Diesel bill Rs 485 total amount"},
        raw_ocr_hint=None,
        expected_kind="auto",
        vehicle_hint=None,
    )
    assert bill_check.get("brand_hint") != "Eicher"

    # 4. Indian plate OCR glare confusables
    assert fix_indian_plate_ocr_confusables("TN 3G AT 46O9") == "TN36AT4609"
    assert fix_indian_plate_ocr_confusables("TN36 BT 924G") == "TN36BT9246"
    assert fix_indian_plate_ocr_confusables("3G AP 437S") == "36AP4375"
    dec = decode_indian_plate("TN 3G AT 46O9", plate_color="white")
    assert dec["clean_plate"] == "TN36AT4609"
    assert dec["rto_office"] == "Gobichettipalayam"
    assert dec["rto_state"] == "Tamil Nadu"

    # 5. Tamil bumper slogans stripped cleanly from brand/model hints
    mahindra = enrich_multi_asset_extraction(
        {
            "meter_type": "vehicle",
            "brand_hint": "Mahindra",
            "model_hint": "NOVO 755 DI விவசாயம்",
            "detected_text": "Mahindra NOVO 755 DI விவசாயம்",
        },
        raw_ocr_hint=None,
        expected_kind="vehicle",
        vehicle_hint=None,
    )
    assert mahindra["model_hint"] == "NOVO 755 DI"

    # 6. Dual-LCD glare tractor meter clusters (matches SAMBLE 1.49.35 PM & 1.49.51 PM)
    m1 = parse_trams_ocr_text("RPM 1470 TRIP B 419.3 1 732.5 HRS", expected_kind="hour_meter")
    assert m1["reading_value"] == 1732.5 and m1["unit"] == "Hours"
    m2 = parse_trams_ocr_text("RPM x100 108.2 911O.5 HOURS 12.4V", expected_kind="hour_meter")
    assert m2["reading_value"] == 9110.5 and m2["unit"] == "Hours"

    # 7. Expanded Indian model KB coverage
    bb = enrich_multi_asset_extraction({"meter_type": "vehicle", "detected_text": "BharatBenz 1617R"}, None, "vehicle", None)
    assert bb["brand_hint"] == "BharatBenz" and bb["vehicle_type_hint"] == "Lorry"
    sw = enrich_multi_asset_extraction({"meter_type": "vehicle", "detected_text": "Swaraj 963 FE"}, None, "vehicle", None)
    assert sw["brand_hint"] == "Swaraj" and sw["model_hint"] == "963 FE"
    harv = enrich_multi_asset_extraction({"meter_type": "unknown", "detected_text": "Kartar 4000 combine harvester"}, None, "auto", None)
    assert harv["detected_asset_kind"] == "vehicle" and harv["vehicle_type_hint"] == "Harvester"
    spr = enrich_multi_asset_extraction({"meter_type": "unknown", "detected_text": "Tractor boom sprayer"}, None, "auto", None)
    assert spr["detected_asset_kind"] == "implement" and spr["implement_category_hint"] == "Sprayer"
    ridger = enrich_multi_asset_extraction({"meter_type": "unknown", "detected_text": "3 row ridger bund former"}, None, "auto", None)
    assert ridger["detected_asset_kind"] == "implement" and ridger["implement_category_hint"] == "Ridger"


def test_dead_url_cache_and_exact_variant_bonus() -> None:
    from app.services.image_selector import (
        _DEAD_URL_CACHE,
        _exact_variant_bonus,
        _is_dead_url,
        _mark_dead_url,
    )

    dead = "https://upload.wikimedia.org/wikipedia/commons/dead/missing_404.png"
    _DEAD_URL_CACHE.pop(dead, None)
    assert not _is_dead_url(dead)
    _mark_dead_url(dead)
    assert _is_dead_url(dead)
    _DEAD_URL_CACHE.pop(dead, None)

    ev_bonus = _exact_variant_bonus(
        "https://thumb.wikimedia.org/wikipedia/commons/thumb/e/ea/2020_Tata_Nexon_EV_%28India%29_front_view.png/960px-2020_Tata_Nexon_EV_%28India%29_front_view.png",
        asset_kind="vehicle",
        model_name="Nexon EV",
        vehicle_type_name="SUV",
        implement_name=None,
    )
    non_ev_bonus = _exact_variant_bonus(
        "https://thumb.wikimedia.org/wikipedia/commons/thumb/e/e5/2023_Tata_Nexon_XZA%2B_front_view.jpg/960px-2023_Tata_Nexon_XZA%2B_front_view.jpg",
        asset_kind="vehicle",
        model_name="Nexon EV",
        vehicle_type_name="SUV",
        implement_name=None,
    )
    assert ev_bonus > non_ev_bonus
