"""FastAPI application entry point for AI Knowledge Hub."""

from contextlib import asynccontextmanager
import logging
import time
from typing import AsyncIterator
from uuid import uuid4

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1 import api_router as api_v1_router
from app.api.v1.health import health_check
from app.config import Settings, get_settings
from app.database.session import dispose_engines
from app.schemas.common import ErrorResponse, HealthResponse
from app.services import embedding_service, llm_service
from app.services.llm_service import LLMServiceError

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and shutdown lifecycle."""
    settings = get_settings()
    settings.upload_dir_path.mkdir(parents=True, exist_ok=True)
    logger.info("Starting %s v%s (%s)", settings.APP_NAME, settings.APP_VERSION, settings.ENVIRONMENT)
    if settings.EMBEDDING_WARMUP_ON_STARTUP:
        try:
            embedding_service.get_embedding_model(settings)
        except Exception:
            logger.warning("Embedding warmup on startup failed; model will load lazily on first request.")
    yield
    llm_service.close_http_clients()
    dispose_engines()
    logger.info("Shutting down %s", settings.APP_NAME)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()

    app = FastAPI(
        title=resolved_settings.APP_NAME,
        version=resolved_settings.APP_VERSION,
        description="Intelligent Document & Research Agent backend API.",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    if settings is not None:
        app.dependency_overrides[get_settings] = lambda: resolved_settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid4().hex[:12]
        path = request.url.path
        if "/agent" in path:
            module_name = "agent"
        elif "/chat" in path:
            module_name = "rag_chat"
        elif "/summarize" in path or "/summaries" in path:
            module_name = "summarizer"
        elif "/compare" in path:
            module_name = "comparison"
        elif "/study" in path:
            module_name = "study"
        elif "/research" in path:
            module_name = "research"
        else:
            module_name = "api"
        tokens = llm_service.set_request_context(request_id=request_id, module=module_name)
        started = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            response.headers["X-Request-ID"] = request_id
            if module_name != "api" or response.status_code >= 400:
                logger.info(
                    "http_event=completed request_id=%s module=%s method=%s path=%s status=%s duration_ms=%.1f",
                    request_id,
                    module_name,
                    request.method,
                    path,
                    response.status_code,
                    elapsed_ms,
                )
            return response
        finally:
            llm_service.reset_request_context(tokens)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Return consistent JSON payload on request validation failures."""
        payload = ErrorResponse(
            detail="Invalid request payload or query parameters.",
            code="VALIDATION_ERROR",
            path=str(request.url.path),
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={**payload.model_dump(), "errors": jsonable_encoder(exc.errors())},
        )

    @app.exception_handler(LLMServiceError)
    async def llm_exception_handler(request: Request, exc: LLMServiceError) -> JSONResponse:
        """Return structured non-leaking JSON error when the LLM provider fails or is unconfigured."""
        payload = ErrorResponse(
            detail=str(exc),
            code="LLM_SERVICE_ERROR",
            path=str(request.url.path),
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """Prevent internal stack traces from leaking in API responses."""
        logger.exception("Unhandled error on %s", request.url.path, exc_info=exc)
        payload = ErrorResponse(
            detail="An unexpected internal error occurred.",
            code="INTERNAL_SERVER_ERROR",
            path=str(request.url.path),
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )

    @app.get("/", tags=["System"], summary="API root")
    def root() -> dict[str, str]:
        """Provide basic service discovery metadata."""
        return {
            "name": resolved_settings.APP_NAME,
            "version": resolved_settings.APP_VERSION,
            "docs": "/docs",
            "health": "/health",
            "api_v1": resolved_settings.API_V1_PREFIX,
        }

    @app.get("/health", response_model=HealthResponse, tags=["System"], summary="Root health check")
    def root_health() -> HealthResponse:
        """Expose root-level health endpoint for container and local probes."""
        return health_check(resolved_settings)

    app.include_router(api_v1_router, prefix=resolved_settings.API_V1_PREFIX)
    return app


app = create_app()
