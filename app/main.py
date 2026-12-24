from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, Header, HTTPException, status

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
    AiChatTurnRequest,
    AiChatTurnResponse,
    AiMeterExtractRequest,
    AiMeterExtractionResponse,
    AiProviderStatusItem,
    AiRagSearchResponse,
)
from app.security import verify_internal_service_token


def create_app(
    settings_override: Settings | None = None,
    extra_providers: dict[str, AiProviderInterface] | None = None,
) -> FastAPI:
    settings = settings_override or get_settings()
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

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {
            "status": "Healthy",
            "ragChunksLoaded": rag_store.chunk_count,
            "providers": [p.model_dump() for p in registry.list_statuses()],
        }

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

    return app


app = create_app()
