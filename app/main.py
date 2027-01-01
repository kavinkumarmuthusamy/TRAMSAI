from contextlib import asynccontextmanager
from datetime import datetime, timezone
from fastapi import Depends, FastAPI, Header, HTTPException, Response, status

from app.config import Settings, get_settings
from app.ocr.meter_extractor import extract_meter_or_document
from app.orchestrator.chat_service import run_chat_turn
from app.providers.base import (
    AiProviderInterface,
    ProviderInvocationError,
    ProviderNotConfiguredError,
    ProviderUnsupportedCapabilityError,
)
from app.providers.registry import ProviderRegistry
from app.rag.store import ApprovedRagStore
from app.schemas import (
    AiAssetEnrichRequest,
    AiAssetEnrichResponse,
    AiChatTurnRequest,
    AiChatTurnResponse,
    AiExcelAnalyzeRequest,
    AiExcelAnalyzeResponse,
    AiMeterExtractRequest,
    AiMeterExtractionResponse,
    AiOpenDataLookupRequest,
    AiOpenDataLookupResponse,
    AiOpenDataSourceItem,
    AiProviderStatusItem,
    AiRagSearchResponse,
    AiWarmupResponse,
)
from app.security import verify_internal_service_token
from app.services.asset_enricher import enrich_asset_specs
from app.services.excel_parser import analyze_excel_upload
from app.services.internet_image_search import (
    configure_catalog_image_proxy,
    fetch_proxied_catalog_image,
)
from app.services.open_data_apis import (
    convert_currency_open_api,
    decode_vin_open_api,
    fetch_wiki_knowledge_summary,
    get_public_holidays_open_api,
    get_route_distance_and_fuel_estimate,
    get_weather_and_field_advisory,
    list_make_models_open_api,
    list_open_data_sources,
    lookup_india_pincode,
)


def create_app(
    settings_override: Settings | None = None,
    extra_providers: dict[str, AiProviderInterface] | None = None,
) -> FastAPI:
    settings = settings_override or get_settings()
    configure_catalog_image_proxy(settings.resolved_public_base_url(), settings.tramsai_internal_key)
    rag_store = ApprovedRagStore(settings.resolved_docs_path())
    registry = ProviderRegistry(settings, extra_providers=extra_providers)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if rag_store.chunk_count == 0:
            rag_store.load_directory(settings.resolved_docs_path())
        yield

    app = FastAPI(
        title="TRAMSAI Service",
        version="1.0.0",
        docs_url="/docs",
        lifespan=lifespan,
    )

    async def _require_internal_auth(
        x_internal_service_token: str | None = Header(default=None),
    ) -> None:
        await verify_internal_service_token(settings, x_internal_service_token)

    @app.api_route("/", methods=["GET", "HEAD"])
    @app.api_route("/ping", methods=["GET", "HEAD"])
    async def ping() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "TRAMSAI",
            "timestampUtc": datetime.now(timezone.utc).isoformat(),
        }

    @app.api_route("/health", methods=["GET", "HEAD"])
    async def health() -> dict[str, object]:
        return {
            "status": "Healthy",
            "ragChunksLoaded": rag_store.chunk_count,
            "failoverEnabled": settings.allow_provider_failover,
            "checkedAtUtc": datetime.now(timezone.utc).isoformat(),
            "providers": [p.model_dump() for p in registry.list_statuses()],
        }

    @app.get("/api/v1/warmup", response_model=AiWarmupResponse, dependencies=[Depends(_require_internal_auth)])
    async def warmup(probe_provider: bool = False, preferred_provider: str | None = None) -> AiWarmupResponse:
        if rag_store.chunk_count == 0:
            rag_store.load_directory(settings.resolved_docs_path())

        enabled = [p.provider_key for p in registry.list_statuses() if p.enabled]
        now_iso = datetime.now(timezone.utc).isoformat()

        if not probe_provider:
            return AiWarmupResponse(
                status="Ready",
                rag_chunks_loaded=rag_store.chunk_count,
                enabled_providers=enabled,
                failover_enabled=settings.allow_provider_failover,
                fallback_order=settings.fallback_provider_order,
                checked_at_utc=now_iso,
                provider_probe_used=False,
            )

        try:
            turn_res, fallback_notice = await registry.complete_chat_with_failover(
                preferred_provider=preferred_provider or "gemini",
                allow_failover=True,
                system_prompt="You are performing a health check. Reply briefly with OK.",
                user_message="OK",
                history=[],
                tools=[],
                tool_round_outputs=[],
            )
            return AiWarmupResponse(
                status="Ready",
                rag_chunks_loaded=rag_store.chunk_count,
                enabled_providers=enabled,
                failover_enabled=settings.allow_provider_failover,
                fallback_order=settings.fallback_provider_order,
                checked_at_utc=now_iso,
                provider_probe_used=True,
                active_provider_key=turn_res.usage.provider_key,
                active_model_name=turn_res.usage.model_name,
                probe_reply=turn_res.reply_text[:120],
                fallback_notice=fallback_notice,
            )
        except ProviderNotConfiguredError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
        except ProviderInvocationError as exc:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    @app.get("/api/v1/catalog-image")
    async def catalog_image_proxy(url: str, sig: str) -> Response:
        code, media_type, body = await fetch_proxied_catalog_image(url, sig)
        if code != 200:
            raise HTTPException(status_code=code, detail=body.decode("utf-8", errors="ignore"))
        return Response(
            content=body,
            media_type=media_type,
            headers={
                "Cache-Control": "public, max-age=86400",
                "Cross-Origin-Resource-Policy": "cross-origin",
                "Access-Control-Allow-Origin": "*",
            },
        )

    @app.get("/api/v1/providers", response_model=list[AiProviderStatusItem], dependencies=[Depends(_require_internal_auth)])
    async def list_providers() -> list[AiProviderStatusItem]:
        return registry.list_statuses()

    @app.post("/api/v1/chat/turn", response_model=AiChatTurnResponse, dependencies=[Depends(_require_internal_auth)])
    async def chat_turn(req: AiChatTurnRequest) -> AiChatTurnResponse:
        try:
            return await run_chat_turn(req, registry, rag_store)
        except ProviderNotConfiguredError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
        except ProviderInvocationError as exc:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    @app.post("/api/v1/ocr/meter", response_model=AiMeterExtractionResponse, dependencies=[Depends(_require_internal_auth)])
    async def ocr_meter(req: AiMeterExtractRequest) -> AiMeterExtractionResponse:
        try:
            return await extract_meter_or_document(req, registry, settings)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except ProviderUnsupportedCapabilityError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except ProviderNotConfiguredError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
        except ProviderInvocationError as exc:
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc

    @app.get("/api/v1/rag/search", response_model=AiRagSearchResponse, dependencies=[Depends(_require_internal_auth)])
    async def rag_search(q: str, top_k: int = 4) -> AiRagSearchResponse:
        safe_k = max(1, min(10, top_k))
        return AiRagSearchResponse(query=q, citations=rag_store.search(q, top_k=safe_k))

    @app.post("/api/v1/assets/enrich", response_model=AiAssetEnrichResponse, dependencies=[Depends(_require_internal_auth)])
    async def assets_enrich(req: AiAssetEnrichRequest) -> AiAssetEnrichResponse:
        return await enrich_asset_specs(req, registry, settings)

    @app.post("/api/v1/excel/analyze", response_model=AiExcelAnalyzeResponse, dependencies=[Depends(_require_internal_auth)])
    async def excel_analyze(req: AiExcelAnalyzeRequest) -> AiExcelAnalyzeResponse:
        try:
            return analyze_excel_upload(req)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.get("/api/v1/open-data/catalog", response_model=list[AiOpenDataSourceItem], dependencies=[Depends(_require_internal_auth)])
    async def open_data_catalog() -> list[AiOpenDataSourceItem]:
        return [AiOpenDataSourceItem(**item) for item in list_open_data_sources()]

    @app.post("/api/v1/open-data/lookup", response_model=AiOpenDataLookupResponse, dependencies=[Depends(_require_internal_auth)])
    async def open_data_lookup(req: AiOpenDataLookupRequest) -> AiOpenDataLookupResponse:
        if not settings.enable_open_data_apis:
            return AiOpenDataLookupResponse(
                found=False,
                source_id="disabled",
                source_name="Open Data Disabled",
                title="Open-source data APIs are disabled",
                message="Enable ENABLE_OPEN_DATA_APIS=true to query live open data.",
            )

        data: dict[str, object] | None = None
        if req.kind == "weather":
            data = await get_weather_and_field_advisory(req.query)
        elif req.kind == "route":
            data = await get_route_distance_and_fuel_estimate(
                req.origin or "",
                req.destination or "",
                mileage_kmpl=req.mileage_kmpl,
                fuel_price_inr=req.fuel_price_inr or settings.default_fuel_price_inr,
            )
        elif req.kind == "pincode":
            data = await lookup_india_pincode(req.query)
        elif req.kind == "vin":
            data = await decode_vin_open_api(req.query)
        elif req.kind == "models":
            data = await list_make_models_open_api(req.query)
        elif req.kind == "wiki":
            data = await fetch_wiki_knowledge_summary(req.query)
        elif req.kind == "currency":
            data = await convert_currency_open_api(
                req.amount or 1.0,
                req.from_currency or "USD",
                req.to_currency or "INR",
            )
        elif req.kind == "holidays":
            data = await get_public_holidays_open_api(year=req.year, country_code=req.country_code)

        if not data:
            return AiOpenDataLookupResponse(
                found=False,
                source_id=req.kind,
                source_name="Open Data",
                title=f"No result found for {req.kind}",
                message="Try a more specific city, route, 6-digit PIN code, 17-char VIN, or topic.",
            )

        return AiOpenDataLookupResponse(
            found=True,
            source_id=str(data.get("source_id") or req.kind),
            source_name=str(data.get("source_name") or req.kind),
            title=str(data.get("location") or data.get("title") or data.get("vin") or data.get("make") or data.get("query") or req.kind),
            data=data,
        )

    return app


app = create_app()
