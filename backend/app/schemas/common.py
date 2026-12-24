"""Shared Pydantic schemas for system health, configuration status, and errors."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: Literal["ok"] = "ok"
    app_name: str
    version: str
    environment: str
    timestamp: datetime


class IntegrationStatus(BaseModel):
    """Non-sensitive status of external service integrations."""

    supabase_configured: bool
    database_configured: bool = False
    database_connected: bool = False
    database_status: str = "Not configured"
    llm_provider: str = "groq"
    llm_fallback_provider: str | None = "openrouter"
    llm_configured: bool = False
    llm_model: str = ""
    llm_primary_status: str = "unconfigured"
    llm_fallback_status: str = "disabled"
    llm_cooldown_active: bool = False
    groq_configured: bool = False
    groq_model: str = ""
    openrouter_configured: bool
    openrouter_model: str
    embedding_model: str
    embedding_dimension: int
    embedding_model_loaded: bool = False


class ModuleStatus(BaseModel):
    """Implementation status for an application module."""

    id: str
    name: str
    phase: int
    status: Literal["active", "planned"]


class SystemStatusResponse(BaseModel):
    """Detailed system status and configuration summary."""

    status: Literal["ok"] = "ok"
    app_name: str
    version: str
    environment: str
    api_prefix: str
    allowed_extensions: list[str]
    max_upload_size_mb: int
    integrations: IntegrationStatus
    modules: list[ModuleStatus] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    """Standardized API error payload."""

    detail: str
    code: str
    path: str | None = None
