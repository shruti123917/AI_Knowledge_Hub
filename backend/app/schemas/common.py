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
    llm_fallback_providers: list[str] = Field(default_factory=list)
    llm_provider_chain: list[str] = Field(default_factory=list)
    llm_configured: bool = False
    llm_model: str = ""
    llm_primary_status: str = "unconfigured"
    llm_fallback_status: str = "disabled"
    llm_cooldown_active: bool = False
    groq_configured: bool = False
    groq_model: str = ""
    gemini_configured: bool = False
    gemini_model: str = ""
    openrouter_configured: bool
    openrouter_model: str
    ollama_configured: bool = False
    ollama_model: str = ""
    user_quota_enabled: bool = True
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


class FeatureQuotaStatus(BaseModel):
    """Daily usage and remaining allowance for a single AI feature."""

    feature: str
    label: str
    used: int
    limit: int
    remaining: int | None = None
    unlimited: bool = False


class UserQuotaStatusResponse(BaseModel):
    """Authenticated user's daily quota summary across AI features."""

    enabled: bool
    date: str
    resets_at: str
    active_agent_runs: int = 0
    max_concurrent_agent_runs: int = 1
    features: list[FeatureQuotaStatus] = Field(default_factory=list)
