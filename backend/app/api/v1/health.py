"""Health and system status endpoints."""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from app.config import Settings, get_settings
from app.database.session import check_database_connection
from app.schemas.common import (
    HealthResponse,
    IntegrationStatus,
    ModuleStatus,
    SystemStatusResponse,
)
from app.services import embedding_service, llm_service

router = APIRouter()

MODULE_ROADMAP: list[ModuleStatus] = [
    ModuleStatus(id="platform", name="Platform Core & Configuration", phase=1, status="active"),
    ModuleStatus(id="documents", name="Document Management & Supabase", phase=2, status="active"),
    ModuleStatus(id="pipeline", name="Extraction, Chunking & Embeddings", phase=3, status="active"),
    ModuleStatus(id="rag_chat", name="Semantic Search & RAG Chat", phase=4, status="active"),
    ModuleStatus(id="summary_compare", name="Summarizer & Document Comparison", phase=5, status="active"),
    ModuleStatus(id="study", name="Study Mode & Quizzes", phase=5, status="active"),
    ModuleStatus(id="research", name="Research Intelligence", phase=5, status="active"),
    ModuleStatus(id="agent", name="LangGraph AI Research Agent", phase=6, status="active"),
]


@router.get("/health", response_model=HealthResponse, summary="Service health check")
def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return service liveness metadata."""
    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        timestamp=datetime.now(timezone.utc),
    )


@router.get("/system/status", response_model=SystemStatusResponse, summary="System status and configuration")
def system_status(settings: Settings = Depends(get_settings)) -> SystemStatusResponse:
    """Return non-sensitive runtime configuration, database connectivity, and module readiness."""
    db_connected, db_status = check_database_connection(settings)

    primary_provider = settings.active_llm_provider
    fallback_provider = settings.active_llm_fallback_provider
    primary_model = settings.get_provider_model(primary_provider)
    primary_cooldown = llm_service.get_provider_cooldown_reason(primary_provider, primary_model)
    if not settings.is_provider_configured(primary_provider):
        primary_status = "unconfigured"
    elif primary_cooldown:
        primary_status = f"cooldown:{primary_cooldown}"
    else:
        primary_status = "configured"

    if not fallback_provider:
        fallback_status = "disabled"
    elif not settings.is_provider_configured(fallback_provider):
        fallback_status = "unconfigured"
    else:
        fb_model = settings.get_provider_model(fallback_provider)
        fb_cooldown = llm_service.get_provider_cooldown_reason(fallback_provider, fb_model)
        fallback_status = f"cooldown:{fb_cooldown}" if fb_cooldown else "configured"

    return SystemStatusResponse(
        status="ok",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        api_prefix=settings.API_V1_PREFIX,
        allowed_extensions=settings.allowed_extensions_list,
        max_upload_size_mb=settings.MAX_UPLOAD_SIZE_MB,
        integrations=IntegrationStatus(
            supabase_configured=settings.is_supabase_configured,
            database_configured=settings.is_database_configured,
            database_connected=db_connected,
            database_status=db_status,
            llm_provider=primary_provider,
            llm_fallback_provider=fallback_provider,
            llm_configured=settings.is_llm_configured,
            llm_model=settings.active_llm_model,
            llm_primary_status=primary_status,
            llm_fallback_status=fallback_status,
            llm_cooldown_active=bool(primary_cooldown),
            groq_configured=settings.is_groq_configured,
            groq_model=settings.GROQ_MODEL.strip(),
            openrouter_configured=settings.is_openrouter_configured,
            openrouter_model=settings.OPENROUTER_MODEL,
            embedding_model=settings.EMBEDDING_MODEL,
            embedding_dimension=settings.EMBEDDING_DIMENSION,
            embedding_model_loaded=embedding_service.is_embedding_model_loaded(settings),
        ),
        modules=MODULE_ROADMAP,
    )
