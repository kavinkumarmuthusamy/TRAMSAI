from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from app.config import Settings
from app.language.normalizer import normalize_user_query
from app.ocr.asset_cracker import enrich_multi_asset_extraction
from app.ocr.rto_decoder import decode_indian_plate, normalize_fuel_combination
from app.orchestrator.inbuilt_solver import try_resolve_inbuilt
from app.orchestrator.inbuilt_write_parsers import try_resolve_inbuilt_writes
from app.providers.base import AiProviderInterface, ProviderTurnResult
from app.providers.registry import ProviderRegistry
from app.schemas import (
    AiAssetEnrichRequest,
    AiChatTurnRequest,
    AiHistoryTurn,
    AiToolDefinition,
    AiToolExecutionOutput,
    AiUsageMetrics,
)
from app.services.asset_enricher import enrich_asset_specs


class _EnrichProviderStub(AiProviderInterface):
    def __init__(self, key: str, model: str, payload: dict[str, Any]) -> None:
        self.provider_key = key
        self.display_name = key.title()
        self.supports_vision = True
        self.supports_tools = True
        self._model = model
        self._payload = payload
        self.calls = 0

    @property
    def model_name(self) -> str:
        return self._model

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
        self.calls += 1
        return ProviderTurnResult(
            reply_text=json.dumps(self._payload),
            usage=AiUsageMetrics(
                provider_key=self.provider_key,
                model_name=self._model,
                prompt_tokens=40,
                completion_tokens=30,
                total_tokens=70,
                latency_ms=25,
            ),
        )

    async def extract_meter_json(
        self,
        *,
        instruction_prompt: str,
        mime_type: str,
        image_base64: str,
        images: list[tuple[str, str]] | None = None,
    ) -> tuple[dict[str, Any], AiUsageMetrics]:
        return dict(self._payload), AiUsageMetrics(provider_key=self.provider_key, model_name=self._model)


def test_rto_decoder_and_plate_color_fuel_confirmation() -> None:
    tn36 = decode_indian_plate("TN 36 AT 4609", plate_color="white")
    assert tn36["clean_plate"] == "TN36AT4609"
    assert tn36["is_complete_plate"] is True
    assert tn36["rto_code"] == "TN-36"
    assert tn36["rto_state"] == "Tamil Nadu"
    assert tn36["rto_office"] == "Gobichettipalayam"

    ev_green = decode_indian_plate("KA01AE1234", plate_color="green")
    assert ev_green["rto_state"] == "Karnataka"
    assert ev_green["inferred_fuel_from_plate"] == "Electric"
    assert "Green EV" in (ev_green["plate_series_type"] or "")

    rental_black = decode_indian_plate("MH12DE4455", plate_color="black")
    assert rental_black["inferred_ownership"] == "Rental"
    assert rental_black["rto_office"] == "Pune"

    bh = decode_indian_plate("22BH1234AA")
    assert bh["is_complete_plate"] is True
    assert "Bharat" in (bh["rto_office"] or "")


def test_normalize_single_and_joined_fuel_combinations() -> None:
    assert normalize_fuel_combination("ev") == "Electric"
    assert normalize_fuel_combination("desiel") == "Diesel"
    assert normalize_fuel_combination("gas") == "CNG"
    assert normalize_fuel_combination("Petrol + CNG") == "Petrol + CNG"
    assert normalize_fuel_combination("petrol/cng") == "Petrol + CNG"
    assert normalize_fuel_combination("Petrol + EV Hybrid") == "Petrol + Electric"
    assert normalize_fuel_combination("diesel hybrid") == "Diesel + Electric"
    assert normalize_fuel_combination(None, fuel_signals=["green EV plate", "charging port"]) == "Electric"
    assert normalize_fuel_combination(None, plate_color="green") == "Electric"


def test_green_plate_vision_output_forces_electric_and_rto_fill() -> None:
    enriched = enrich_multi_asset_extraction(
        {
            "meter_type": "vehicle",
            "detected_asset_kind": "vehicle",
            "vehicle_hint": "TN 38 EV 1001",
            "plate_color": "green",
            "fuel_signals": ["green EV plate"],
            "detected_text": "TATA NEXON TN38EV1001",
        },
        raw_ocr_hint=None,
        expected_kind="vehicle",
        vehicle_hint=None,
    )
    assert enriched["fuel_type_hint"] == "Electric"
    assert enriched["rto_state"] == "Tamil Nadu"
    assert "Coimbatore" in (enriched["rto_office"] or "")


@pytest.mark.anyio
async def test_multi_third_party_ai_consensus_enriches_partial_clues() -> None:
    gem_stub = _EnrichProviderStub(
        "gemini",
        "gemini-3.5-flash-lite",
        {
            "asset_kind": "vehicle",
            "brand_name": "Maruti Suzuki",
            "model_name": "Super Carry S-CNG",
            "vehicle_category_name": "Commercial",
            "vehicle_type_name": "Mini Truck",
            "fuel_type_name": "Petrol + CNG",
            "supports_implements": False,
            "recommended_top_speed": 80,
            "typical_power_or_capacity": "1196 cc Bi-Fuel Petrol+CNG (625 kg)",
            "service_interval_hint": "10,000 km",
            "confidence": 0.93,
        },
    )
    openai_stub = _EnrichProviderStub(
        "openai",
        "gpt-4o-mini",
        {
            "asset_kind": "vehicle",
            "brand_name": "Maruti Suzuki",
            "model_name": "Super Carry S-CNG",
            "vehicle_category_name": "Commercial",
            "vehicle_type_name": "Mini Truck",
            "fuel_type_name": "Petrol + CNG",
            "supports_implements": False,
            "recommended_top_speed": 80,
            "description": "Compact bi-fuel Petrol + CNG commercial mini-truck for urban payload.",
            "confidence": 0.91,
        },
    )
    settings = Settings(_env_file=None, ALLOW_MOCK_LLM_FOR_TESTS=True)
    registry = ProviderRegistry(
        settings,
        extra_providers={"gemini": gem_stub, "openai": openai_stub},
    )

    res = await enrich_asset_specs(
        AiAssetEnrichRequest(
            query="TN36AT4609 Super Carry S-CNG",
            vehicle_number="TN36AT4609",
            use_multi_ai=True,
        ),
        registry,
        settings,
    )

    assert gem_stub.calls == 1
    assert openai_stub.calls == 1
    assert res.usage.provider_key == "multi-ai"
    assert res.rto_state == "Tamil Nadu"
    assert res.rto_office == "Gobichettipalayam"
    assert res.brand_name == "Maruti Suzuki"
    assert res.fuel_type_name == "Petrol + CNG"
    assert res.recommended_top_speed == 80.0
    assert "trams-kb" in res.contributing_providers
    assert "gemini" in res.contributing_providers
    assert "openai" in res.contributing_providers


def test_inbuilt_solver_and_parsers_support_plate_lookup_and_joined_fuel_entry() -> None:
    # 1. Green EV onboarding in chat -> infers Electric + Nexon EV + Coimbatore RTO
    msg_ev = "Add vehicle TN38EV1001 Tata Nexon EV green plate"
    req_ev = AiChatTurnRequest(message=msg_ev, language="en", reference_date="2026-12-31")
    res_ev = try_resolve_inbuilt_writes(
        req_ev,
        normalize_user_query(msg_ev, "en", "2026-12-31"),
        set(msg_ev.lower().split()),
        "TN38EV1001",
        [],
        {},
        {"create_vehicle"},
        0.0,
    )
    assert res_ev is not None
    assert res_ev.status == "tool_calls"
    args_ev = res_ev.tool_calls[0].arguments
    assert args_ev["vehicleNumber"] == "TN38EV1001"
    assert args_ev["fuelName"] == "Electric"
    assert args_ev["brandName"] == "Tata"

    # 2. Joined fuel onboarding in chat -> Petrol + CNG
    msg_cng = "Add vehicle TN36AT4609 Maruti Eeco Petrol + CNG"
    req_cng = AiChatTurnRequest(message=msg_cng, language="en", reference_date="2026-12-31")
    res_cng = try_resolve_inbuilt_writes(
        req_cng,
        normalize_user_query(msg_cng, "en", "2026-12-31"),
        set(msg_cng.lower().split()),
        "TN36AT4609",
        [],
        {},
        {"create_vehicle"},
        0.0,
    )
    assert res_cng is not None
    assert res_cng.tool_calls[0].arguments["fuelName"] == "Petrol + CNG"

    # 3. Plate / Spec lookup read routes to enrich_asset_specs
    msg_q = "Check plate TN36AT4609 rto specs"
    req_q = AiChatTurnRequest(
        message=msg_q,
        language="en",
        reference_date="2026-12-31",
        permitted_tools=[
            AiToolDefinition(
                name="enrich_asset_specs",
                description="Enrich",
                is_write=False,
                menu_key="ai_assistant",
                required_action="View",
            )
        ],
    )
    res_q = try_resolve_inbuilt(req_q, normalize_user_query(msg_q, "en", "2026-12-31"), [])
    assert res_q is not None
    assert res_q.status == "tool_calls"
    assert res_q.tool_calls[0].tool_name == "enrich_asset_specs"
    assert res_q.tool_calls[0].arguments["vehicleNumber"] == "TN36AT4609"


def test_custom_non_rc_train_and_equipment_onboarding():
    async def _run():
        settings = Settings(_env_file=None)
        registry = ProviderRegistry(settings)
        return await enrich_asset_specs(
            AiAssetEnrichRequest(
                asset_kind="vehicle",
                query="Express 12674 Electric Train",
                vehicle_number="Express 12674",
                use_multi_ai=False,
            ),
            registry,
            settings,
        )

    res = asyncio.run(_run())
    assert res.vehicle_number == "EXPRESS 12674"
    assert res.vehicle_category_name == "Rail / Train"
    assert res.vehicle_type_name == "Train"
    assert res.fuel_type_name == "Electric"
    assert not any("Registration Plate" in m for m in res.missing_fields)

    msg_train = "Add train Express 12674 Electric"
    req_train = AiChatTurnRequest(message=msg_train, language="en", reference_date="2026-12-31")
    res_train = try_resolve_inbuilt_writes(
        req_train,
        normalize_user_query(msg_train, "en", "2026-12-31"),
        set(msg_train.lower().split()),
        None,
        [12674],
        {},
        {"create_vehicle"},
        0.0,
    )
    assert res_train is not None
    assert res_train.status == "tool_calls"
    args_train = res_train.tool_calls[0].arguments
    assert args_train["vehicleNumber"] == "EXPRESS 12674"
    assert args_train["typeName"] == "Train"
    assert args_train["fuelName"] == "Electric"
