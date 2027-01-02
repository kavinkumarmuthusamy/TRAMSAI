from __future__ import annotations

from collections import Counter
import asyncio
import re
import time
from typing import Any

from app.config import Settings
from app.ocr.asset_cracker import enrich_multi_asset_extraction
from app.ocr.local_bill_ocr import _norm_plate
from app.ocr.rto_decoder import decode_indian_plate, normalize_fuel_combination
from app.providers.registry import ProviderRegistry
from app.schemas import AiAssetEnrichRequest, AiAssetEnrichResponse, AiUsageMetrics
from app.security import sanitize_and_detect_injection
from app.services.image_selector import ImageSelectionResult, extract_color_hint, select_best_catalog_images
from app.services.open_data_apis import (
    decode_vin_open_api,
    extract_vin_candidate,
    fetch_wiki_knowledge_summary,
)

_ENRICH_SYSTEM_PROMPT = """You are a fleet, automotive, rail/train, tractor, commercial transport, EV, bi-fuel CNG/LPG, and industrial machinery technical specialist for TRAMS.
Given partial user clues (registration plate OR custom fleet/train/machine name or number, plate color, brand, model, or attachment name), infer accurate real-world specifications.
Return ONLY valid JSON (no markdown fences) with these exact keys:
{
  "asset_kind": "vehicle" | "implement",
  "brand_name": string | null,
  "model_name": string | null,
  "vehicle_category_name": string (e.g. "Tractor", "Commercial", "Passenger", "Earthmover", "Rail / Train", "Industrial", "Two-Wheeler", "Three-Wheeler") | null,
  "vehicle_type_name": string (e.g. "Tractor", "Lorry", "Mini Truck", "Pickup", "Car", "SUV", "Van", "Bus", "Train", "Locomotive", "Rail Coach", "Auto", "Scooter", "Backhoe Loader", "Excavator", "Harvester") | null,
  "fuel_type_name": "Electric" | "Diesel" | "Petrol" | "CNG" | "LPG" | "Petrol + CNG" | "Petrol + LPG" | "Petrol + Electric" | "Diesel + Electric" | null,
  "supports_implements": true | false | null,
  "recommended_top_speed": number (km/h) | null,
  "manufacturing_year_hint": integer | null,
  "ownership_type_hint": "Own" | "Rental" | "Lease" | null,
  "typical_power_or_capacity": short string e.g. "55 HP Turbo Diesel" or "40.5 kWh EV Battery" or "4500 HP Electric Locomotive" | null,
  "service_interval_hint": short string e.g. "250 Hours" or "10,000 km" | null,
  "implement_category": string e.g. "Plough Unit" | "Loader Bucket" | "Rail Wagon" | "Trailer" | null,
  "implement_name": string | null,
  "compatible_vehicle_type": string e.g. "Tractor" | "Train" | "Lorry" | null,
  "rto_state": string | null,
  "rto_office": string | null,
  "description": concise 1-sentence technical summary | null,
  "confidence": number between 0.0 and 1.0
}

STRICT RULES:
- Accept BOTH road registration plates AND custom names/numbers (such as train names/numbers like Express 12674, rail coaches, forklifts, cranes, or custom fleet IDs).
- Green number plate ALWAYS indicates "Electric" (EV) unless explicitly dual-fuel Diesel+Electric hybrid.
- Black plate with yellow text indicates "Rental" ownership.
- Supported joined fuels: "Petrol + CNG", "Petrol + LPG", "Petrol + Electric", "Diesel + Electric".
- Never invent a fake registration plate; keep user-supplied numbers/names accurate."""


def _clean_text(val: object, max_len: int = 160) -> str | None:
    if not isinstance(val, str):
        return None
    s = sanitize_and_detect_injection(val, max_chars=max_len).sanitized_text.strip()
    return s or None


def _num_val(raw: object) -> float | None:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        v = float(raw)
        return v if 0 < v < 400 else None
    if isinstance(raw, str):
        try:
            v = float(raw.replace(",", "").strip())
            return v if 0 < v < 400 else None
        except ValueError:
            return None
    return None


def _pick_consensus_str(candidates: list[str | None]) -> str | None:
    cleaned = [c.strip() for c in candidates if isinstance(c, str) and c.strip()]
    if not cleaned:
        return None
    counts = Counter(c.lower() for c in cleaned)
    best_low, _ = counts.most_common(1)[0]
    for c in cleaned:
        if c.lower() == best_low:
            return c
    return cleaned[0]


async def enrich_asset_specs(
    req: AiAssetEnrichRequest,
    registry: ProviderRegistry,
    settings: Settings,
) -> AiAssetEnrichResponse:
    started = time.perf_counter()

    query_clean = _clean_text(req.query, 280)
    raw_vehicle_id = _clean_text(req.vehicle_number, 50)
    raw_plate = raw_vehicle_id or (_norm_plate(query_clean) if query_clean else None)
    plate_color_clean = _clean_text(req.plate_color, 30)
    brand_clean = _clean_text(req.brand_name, 80)
    model_clean = _clean_text(req.model_name, 120)
    cat_clean = _clean_text(req.vehicle_category_name, 80)
    vtype_clean = _clean_text(req.vehicle_type_name, 80)
    fuel_clean = _clean_text(req.fuel_name, 60)
    impl_cat_clean = _clean_text(req.implement_category, 100)
    impl_name_clean = _clean_text(req.implement_name, 150)

    joined_text = " ".join(
        p for p in [query_clean, raw_plate, brand_clean, model_clean, cat_clean, vtype_clean, fuel_clean, impl_cat_clean, impl_name_clean] if p
    ).strip()

    # 1. Stage 1: Deterministic Indian RTO + Plate Color + Model Spec KB (0 tokens)
    kb_seed: dict[str, Any] = {
        "meter_type": "vehicle" if req.asset_kind == "vehicle" else ("implement" if req.asset_kind == "implement" else "unknown"),
        "detected_asset_kind": req.asset_kind if req.asset_kind != "auto" else "",
        "vehicle_hint": raw_plate,
        "plate_color": plate_color_clean,
        "brand_hint": brand_clean,
        "model_hint": model_clean,
        "vehicle_category_hint": cat_clean,
        "vehicle_type_hint": vtype_clean,
        "fuel_type_hint": fuel_clean,
        "implement_category_hint": impl_cat_clean,
        "implement_name_hint": impl_name_clean,
        "detected_text": joined_text,
    }
    local_enriched = enrich_multi_asset_extraction(
        kb_seed,
        raw_ocr_hint=query_clean,
        expected_kind=req.asset_kind,
        vehicle_hint=raw_plate,
        image_count=1,
    )
    plate_info = decode_indian_plate(local_enriched.get("vehicle_hint") or raw_plate, plate_color=plate_color_clean)

    contributing: list[str] = []
    if (
        plate_info["rto_state"]
        or local_enriched.get("brand_hint")
        or local_enriched.get("typical_power_or_capacity")
        or local_enriched.get("implement_category_hint")
    ):
        contributing.append("trams-kb")

    # 1B. Stage 1B: Free NHTSA vPIC VIN / Chassis Decode if a 17-char VIN is provided
    vin_decoded_specs: dict[str, str] | None = None
    vin_candidate = extract_vin_candidate(joined_text) if getattr(settings, "enable_open_data_apis", True) else None
    if vin_candidate:
        vin_res = await decode_vin_open_api(vin_candidate)
        if vin_res and vin_res.get("specs"):
            vin_decoded_specs = vin_res["specs"]
            brand_clean = brand_clean or vin_decoded_specs.get("make")
            model_clean = model_clean or vin_decoded_specs.get("model")
            vtype_clean = vtype_clean or vin_decoded_specs.get("vehicle_type") or vin_decoded_specs.get("body_class")
            fuel_clean = fuel_clean or vin_decoded_specs.get("fuel_type_primary")
            if "nhtsa-vpic" not in contributing:
                contributing.append("nhtsa-vpic")

    # 2. Stage 2: Parallel 3rd-Party AI Consensus (Gemini, OpenAI, Claude, DeepSeek, Ollama — only enabled keys!)
    ai_dicts: list[dict[str, Any]] = []
    agg_usage = AiUsageMetrics(provider_key="local-kb", model_name="trams-rto-kb", total_tokens=0)
    fallback_notice: str | None = None

    has_meaningful_clue = len(joined_text) >= 2
    if has_meaningful_clue:
        prompt_payload = {
            "asset_kind_hint": req.asset_kind,
            "user_query": query_clean,
            "vehicle_number": plate_info["clean_plate"] or raw_plate,
            "plate_color": plate_info["plate_color"] or plate_color_clean,
            "decoded_rto": f"{plate_info['rto_code'] or ''} {plate_info['rto_office'] or ''} {plate_info['rto_state'] or ''}".strip() or None,
            "brand_name": brand_clean or local_enriched.get("brand_hint"),
            "model_name": model_clean or local_enriched.get("model_hint"),
            "vehicle_category": cat_clean or local_enriched.get("vehicle_category_hint"),
            "vehicle_type": vtype_clean or local_enriched.get("vehicle_type_hint"),
            "fuel_hint": fuel_clean or local_enriched.get("fuel_type_hint"),
            "implement_category": impl_cat_clean or local_enriched.get("implement_category_hint"),
            "implement_name": impl_name_clean or local_enriched.get("implement_name_hint"),
        }
        provider_hits, agg_usage, fallback_notice = await registry.complete_json_multi_ai(
            preferred_provider=req.preferred_provider,
            use_multi_ai=req.use_multi_ai,
            system_prompt=_ENRICH_SYSTEM_PROMPT,
            user_message=f"Enrich specs for this TRAMS fleet asset clue: {prompt_payload}",
        )
        for pkey, _mname, parsed, _u in provider_hits:
            if pkey not in contributing:
                contributing.append(pkey)
            ai_dicts.append(parsed)

    # 3. Merge Local KB + 3rd-Party AI consensus cleanly
    final_kind_raw = _pick_consensus_str(
        [
            local_enriched.get("detected_asset_kind") if local_enriched.get("detected_asset_kind") in {"vehicle", "implement"} else None,
            *(str(d.get("asset_kind") or "").lower() or None for d in ai_dicts),
        ]
    )
    asset_kind = final_kind_raw if final_kind_raw in {"vehicle", "implement"} else ("implement" if req.asset_kind == "implement" else "vehicle")

    final_brand = brand_clean or _pick_consensus_str([local_enriched.get("brand_hint"), *(_clean_text(d.get("brand_name"), 80) for d in ai_dicts)])
    final_model = model_clean or _pick_consensus_str([local_enriched.get("model_hint"), *(_clean_text(d.get("model_name"), 120) for d in ai_dicts)])
    final_cat = cat_clean or _pick_consensus_str([local_enriched.get("vehicle_category_hint"), *(_clean_text(d.get("vehicle_category_name"), 80) for d in ai_dicts)])
    final_type = vtype_clean or _pick_consensus_str([local_enriched.get("vehicle_type_hint"), *(_clean_text(d.get("vehicle_type_name"), 80) for d in ai_dicts)])

    # Combine fuel signals from KB + AI answers, keeping green EV plate strictly authoritative
    ai_fuels = [
        normalize_fuel_combination(_clean_text(d.get("fuel_type_name"), 60), context_text=joined_text, plate_color=plate_color_clean)
        for d in ai_dicts
    ]
    raw_explicit_fuel = normalize_fuel_combination(fuel_clean, context_text=joined_text, plate_color=plate_color_clean) if fuel_clean else None
    if plate_info["inferred_fuel_from_plate"] == "Electric" and not raw_explicit_fuel:
        final_fuel = "Electric"
    else:
        final_fuel = raw_explicit_fuel or _pick_consensus_str([*ai_fuels, local_enriched.get("fuel_type_hint")])

    impl_votes = [d.get("supports_implements") for d in ai_dicts if isinstance(d.get("supports_implements"), bool)]
    supports_impl = local_enriched.get("supports_implements_hint")
    if supports_impl is None and impl_votes:
        supports_impl = sum(1 for v in impl_votes if v) >= len(impl_votes) / 2.0
    if supports_impl is None and final_type:
        supports_impl = "tractor" in final_type.lower()

    speeds = [_num_val(local_enriched.get("top_speed_hint")), *(_num_val(d.get("recommended_top_speed")) for d in ai_dicts)]
    valid_speeds = [s for s in speeds if s is not None]
    final_speed = round(valid_speeds[0], 1) if valid_speeds else None

    mfg_years = [int(d["manufacturing_year_hint"]) for d in ai_dicts if isinstance(d.get("manufacturing_year_hint"), (int, float)) and 1970 <= int(d["manufacturing_year_hint"]) <= 2035]
    final_mfg_year = mfg_years[0] if mfg_years else None

    final_power = _pick_consensus_str([local_enriched.get("typical_power_or_capacity"), *(_clean_text(d.get("typical_power_or_capacity"), 100) for d in ai_dicts)])
    final_service = _pick_consensus_str([local_enriched.get("service_interval_hint"), *(_clean_text(d.get("service_interval_hint"), 60) for d in ai_dicts)])
    final_own = plate_info["inferred_ownership"] or _pick_consensus_str([local_enriched.get("ownership_type_hint"), *(_clean_text(d.get("ownership_type_hint"), 30) for d in ai_dicts)]) or "Own"
    final_rto_state = plate_info["rto_state"] or _pick_consensus_str([_clean_text(d.get("rto_state"), 60) for d in ai_dicts])
    final_rto_office = plate_info["rto_office"] or _pick_consensus_str([_clean_text(d.get("rto_office"), 80) for d in ai_dicts])

    final_impl_cat = impl_cat_clean or _pick_consensus_str([local_enriched.get("implement_category_hint"), *(_clean_text(d.get("implement_category"), 100) for d in ai_dicts)])
    final_impl_name = impl_name_clean or _pick_consensus_str([local_enriched.get("implement_name_hint"), *(_clean_text(d.get("implement_name"), 150) for d in ai_dicts)])
    final_compat = _pick_consensus_str([vtype_clean, local_enriched.get("vehicle_type_hint"), *(_clean_text(d.get("compatible_vehicle_type"), 80) for d in ai_dicts)]) or "Tractor"

    ai_desc = _pick_consensus_str([_clean_text(d.get("description"), 280) for d in ai_dicts])
    desc_parts = [p for p in [ai_desc, f"Power/Spec: {final_power}" if final_power and (not ai_desc or final_power not in ai_desc) else None, f"Service: Every {final_service}" if final_service and (not ai_desc or final_service not in ai_desc) else None, f"RTO: {final_rto_office}, {final_rto_state}" if final_rto_state and (not ai_desc or final_rto_state not in ai_desc) else None] if p]
    final_desc = " | ".join(desc_parts)[:420] if desc_parts else None

    consensus_notes: list[str] = []
    if final_rto_state:
        rto_lbl = f"{plate_info['rto_code'] or ''} ({final_rto_office}, {final_rto_state})".strip()
        consensus_notes.append(f"RTO verified: {rto_lbl}")
    if plate_info["plate_series_type"]:
        consensus_notes.append(f"Plate type: {plate_info['plate_series_type']}")
    if final_fuel:
        consensus_notes.append(f"Confirmed Fuel: {final_fuel}")
    if len(contributing) > 1:
        consensus_notes.append(f"Cross-checked via {' + '.join(contributing)}")

    has_custom_asset_id = bool(raw_vehicle_id and len(re.sub(r"[^A-Za-z0-9]", "", raw_vehicle_id)) >= 2)
    resolved_vehicle_number = (
        plate_info["clean_plate"]
        if plate_info["is_complete_plate"]
        else (re.sub(r"\s+", " ", raw_vehicle_id).strip().upper() if has_custom_asset_id and raw_vehicle_id else (plate_info["clean_plate"] or raw_plate))
    )

    missing: list[str] = []
    suggested_prompts: list[str] = []
    if asset_kind == "vehicle":
        if not ((plate_info["clean_plate"] and plate_info["is_complete_plate"]) or has_custom_asset_id):
            missing.append("Vehicle / Asset Number or Name")
            suggested_prompts.append("Enter RC plate or custom train/fleet ID (e.g., AB12CD3456 or Express 12674)")
        if not final_brand:
            missing.append("Brand")
            suggested_prompts.append("Enter Brand or Operator name (e.g., Fleet Motors, Rail Corp)")
        if not final_model:
            missing.append("Model Name")
            suggested_prompts.append("Add Model / Unit Name for power, payload & service interval auto-fill")
        if not final_type:
            missing.append("Vehicle Type")
        if not final_fuel:
            missing.append("Fuel Type")
    else:
        if not final_impl_cat:
            missing.append("Implement Category / Master")
        if not final_impl_name:
            missing.append("Implement Name")

    elapsed = max(1, int((time.perf_counter() - started) * 1000))
    if agg_usage.latency_ms == 0:
        agg_usage.latency_ms = elapsed

    confs = [float(d.get("confidence") or 0.0) for d in ai_dicts if isinstance(d.get("confidence"), (int, float))]
    base_conf = max(confs) if confs else (0.88 if final_brand and final_type else (0.75 if final_rto_state or final_brand or has_custom_asset_id else 0.4))

    catalog_candidates: list[str] = []
    catalog_with_veh_candidates: list[str] = []
    knowledge_summary: str | None = None
    wiki_topic = (
        " ".join(p for p in [final_brand, final_model] if p).strip()
        if asset_kind == "vehicle"
        else (final_impl_name or final_impl_cat or "").strip()
    )

    async def _empty_selection() -> ImageSelectionResult:
        return ImageSelectionResult()

    async def _empty_none() -> None:
        return None

    rich_detail = " ".join(p for p in [req.query, final_impl_name, final_impl_cat, final_desc] if p).strip() or None
    color_hint = extract_color_hint(f"{req.query or ''} {final_desc or ''} {final_impl_name or ''}")

    # Only spend 1 Vision-AI contact-sheet call when use_multi_ai is true (quick Find buttons stay 0-token CV ranked unless requested)
    img_task = (
        select_best_catalog_images(
            asset_kind=asset_kind,
            brand_name=final_brand,
            model_name=final_model,
            vehicle_type_name=final_type,
            vehicle_category_name=final_cat,
            implement_category=final_impl_cat,
            implement_name=final_impl_name,
            detail_hint=rich_detail,
            color_hint=color_hint,
            photo_mode="without_vehicle",
            limit=4,
            pool_limit=8,
            registry=registry if req.use_multi_ai else None,
            verify_with_ai=bool(req.use_multi_ai),
        )
        if settings.enable_internet_catalog_images
        else _empty_selection()
    )
    img_with_veh_task = (
        select_best_catalog_images(
            asset_kind="implement",
            implement_category=final_impl_cat,
            implement_name=final_impl_name,
            detail_hint=rich_detail,
            color_hint=color_hint,
            photo_mode="with_vehicle",
            limit=4,
            pool_limit=8,
            registry=None,
            verify_with_ai=False,
        )
        if settings.enable_internet_catalog_images and asset_kind == "implement"
        else _empty_selection()
    )
    wiki_task = (
        fetch_wiki_knowledge_summary(wiki_topic)
        if getattr(settings, "enable_open_data_apis", True) and len(wiki_topic) >= 3
        else _empty_none()
    )
    img_sel, img_with_veh_sel, wiki_data = await asyncio.gather(img_task, img_with_veh_task, wiki_task)
    catalog_candidates = img_sel.urls
    catalog_with_veh_candidates = img_with_veh_sel.urls
    if isinstance(wiki_data, dict) and wiki_data.get("summary"):
        knowledge_summary = str(wiki_data["summary"])[:320]
        if "wikipedia" not in contributing:
            contributing.append("wikipedia")
        if not final_desc:
            final_desc = knowledge_summary

    if vin_decoded_specs:
        vin_hp = vin_decoded_specs.get("engine_hp")
        vin_disp = vin_decoded_specs.get("displacement_l")
        if not final_power and (vin_hp or vin_disp):
            final_power = " / ".join(p for p in [f"{vin_hp} HP" if vin_hp else None, f"{vin_disp}L" if vin_disp else None] if p)
        if not final_mfg_year and vin_decoded_specs.get("model_year", "").isdigit():
            yr = int(vin_decoded_specs["model_year"])
            if 1970 <= yr <= 2035:
                final_mfg_year = yr

    return AiAssetEnrichResponse(
        asset_kind=asset_kind,  # type: ignore[arg-type]
        vehicle_number=resolved_vehicle_number,
        rto_state=final_rto_state,
        rto_office=final_rto_office,
        plate_color=plate_info["plate_color"] or (plate_color_clean.title() if plate_color_clean else None),
        plate_series_type=plate_info["plate_series_type"],
        brand_name=final_brand,
        model_name=final_model,
        vehicle_category_name=final_cat,
        vehicle_type_name=final_type,
        fuel_type_name=final_fuel,
        fuel_signals=list(local_enriched.get("fuel_signals") or []),
        supports_implements=supports_impl,
        recommended_top_speed=final_speed,
        manufacturing_year_hint=final_mfg_year,
        ownership_type_hint=final_own,
        typical_power_or_capacity=final_power,
        service_interval_hint=final_service,
        implement_category=final_impl_cat,
        implement_name=final_impl_name,
        compatible_vehicle_type=final_compat,
        description=final_desc,
        confidence=round(min(1.0, max(0.0, base_conf)), 3),
        contributing_providers=contributing or ["trams-kb"],
        consensus_notes=consensus_notes,
        missing_fields=missing,
        suggested_prompts=suggested_prompts,
        catalog_image_url=catalog_candidates[0] if catalog_candidates else None,
        catalog_image_candidates=catalog_candidates,
        catalog_with_vehicle_candidates=catalog_with_veh_candidates,
        catalog_verified_by_ai=bool(img_sel.verified_by_ai),
        image_selection_summary=img_sel.selection_summary,
        vin_decoded=vin_decoded_specs,
        knowledge_summary=knowledge_summary,
        fallback_notice=fallback_notice,
        usage=agg_usage,
    )
