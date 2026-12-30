"""Application configuration loaded from environment variables via Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_SUPPORTED_LLM_PROVIDERS = ("groq", "gemini", "openrouter", "ollama")
_DISABLED_FALLBACK_VALUES = frozenset({"", "none", "disabled", "false", "off"})


class Settings(BaseSettings):
    """Typed application settings loaded from `.env` and OS environment."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    APP_NAME: str = "AI Knowledge Hub"
    APP_VERSION: str = "0.1.0"
    ENVIRONMENT: Literal["development", "staging", "production"] = "development"
    DEBUG: bool = True
    API_V1_PREFIX: str = "/api/v1"
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"

    # File upload & storage constraints
    MAX_UPLOAD_SIZE_MB: int = Field(default=25, ge=1, le=200)
    UPLOAD_TEMP_DIR: str = "./uploads"
    ALLOWED_EXTENSIONS: str = ".pdf,.docx,.pptx,.txt"
    SUPABASE_STORAGE_BUCKET: str = "knowledge-documents"

    # Supabase / PostgreSQL (Phase 2+)
    SUPABASE_URL: str = ""
    SUPABASE_ANON_KEY: str = ""
    SUPABASE_SERVICE_ROLE_KEY: str = ""
    DATABASE_URL: str = ""

    # Centralized LLM Provider Routing & Reliability
    LLM_PROVIDER: str = "groq"
    # Legacy single fallback provider (kept for backward compatibility)
    LLM_FALLBACK_PROVIDER: str = "openrouter"
    # Ordered comma-separated fallback chain (overrides LLM_FALLBACK_PROVIDER when non-empty)
    # Example: gemini,openrouter,ollama
    LLM_FALLBACK_PROVIDERS: str = ""
    LLM_TIMEOUT: float = Field(default=60.0, ge=5.0, le=300.0)
    LLM_MAX_RETRIES: int = Field(default=2, ge=0, le=5)
    LLM_COOLDOWN_SECONDS: float = Field(default=60.0, ge=0.0, le=600.0)
    LLM_TEMPERATURE: float | None = Field(default=None, ge=0.0, le=1.5)
    LLM_MAX_TOKENS: int | None = Field(default=None, ge=128, le=8192)

    # Groq LLM (Primary Provider)
    GROQ_API_KEY: str = ""
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    GROQ_MODEL: str = ""
    GROQ_FALLBACK_MODEL: str = ""

    # Google Gemini LLM (OpenAI-compatible Free-Tier Provider)
    GEMINI_API_KEY: str = ""
    GEMINI_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    GEMINI_MODEL: str = "gemini-2.5-flash"

    # OpenRouter LLM (Fallback / Secondary Provider)
    OPENROUTER_API_KEY: str = ""
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    OPENROUTER_MODEL: str = "meta-llama/llama-3.1-8b-instruct"
    OPENROUTER_APP_URL: str = "http://localhost:5173"
    OPENROUTER_APP_TITLE: str = "AI Knowledge Hub"
    OPENROUTER_TIMEOUT_SECONDS: float = Field(default=45.0, ge=5.0, le=180.0)
    OPENROUTER_TEMPERATURE: float = Field(default=0.2, ge=0.0, le=1.5)
    OPENROUTER_MAX_TOKENS: int = Field(default=1024, ge=128, le=4096)

    # Ollama Local LLM (Optional Offline Last-Resort Fallback)
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434/v1"
    OLLAMA_MODEL: str = ""
    OLLAMA_TIMEOUT_SECONDS: float = Field(default=90.0, ge=5.0, le=300.0)
    OLLAMA_CONNECT_TIMEOUT_SECONDS: float = Field(default=2.0, ge=0.5, le=30.0)
    OLLAMA_NUM_CTX: int = Field(default=8192, ge=1024, le=131072)

    # Per-User Daily Quotas (sized sensibly for ~10 users sharing free tiers; 0 = unlimited)
    USER_QUOTA_ENABLED: bool = True
    USER_DAILY_CHAT_LIMIT: int = Field(default=30, ge=0, le=10000)
    USER_DAILY_SUMMARY_LIMIT: int = Field(default=10, ge=0, le=1000)
    USER_DAILY_COMPARE_LIMIT: int = Field(default=5, ge=0, le=1000)
    USER_DAILY_STUDY_LIMIT: int = Field(default=8, ge=0, le=1000)
    USER_DAILY_RESEARCH_LIMIT: int = Field(default=5, ge=0, le=1000)
    USER_DAILY_AGENT_LIMIT: int = Field(default=3, ge=0, le=1000)
    USER_MAX_CONCURRENT_AGENT_RUNS: int = Field(default=1, ge=1, le=10)

    @field_validator("LLM_PROVIDER", mode="before")
    @classmethod
    def _validate_llm_provider(cls, value: object) -> str:
        normalized = str(value or "groq").strip().lower()
        if not normalized:
            return "groq"
        if normalized not in _SUPPORTED_LLM_PROVIDERS:
            raise ValueError(
                f"Unsupported LLM_PROVIDER '{normalized}'. Supported values: {', '.join(_SUPPORTED_LLM_PROVIDERS)}."
            )
        return normalized

    @field_validator("LLM_FALLBACK_PROVIDER", mode="before")
    @classmethod
    def _validate_llm_fallback_provider(cls, value: object) -> str:
        normalized = str(value or "").strip().lower()
        if normalized in _DISABLED_FALLBACK_VALUES:
            return ""
        if normalized not in _SUPPORTED_LLM_PROVIDERS:
            raise ValueError(
                f"Unsupported LLM_FALLBACK_PROVIDER '{normalized}'. Supported values: {', '.join(_SUPPORTED_LLM_PROVIDERS)} or empty/none."
            )
        return normalized

    @field_validator("LLM_FALLBACK_PROVIDERS", mode="before")
    @classmethod
    def _validate_llm_fallback_providers(cls, value: object) -> str:
        raw = str(value or "").strip()
        if not raw:
            return ""
        if raw.lower() in _DISABLED_FALLBACK_VALUES:
            return "none"
        items: list[str] = []
        seen: set[str] = set()
        for part in raw.split(","):
            normalized = part.strip().lower()
            if not normalized or normalized in _DISABLED_FALLBACK_VALUES:
                continue
            if normalized not in _SUPPORTED_LLM_PROVIDERS:
                raise ValueError(
                    f"Unsupported provider '{normalized}' in LLM_FALLBACK_PROVIDERS. "
                    f"Supported values: {', '.join(_SUPPORTED_LLM_PROVIDERS)} or none."
                )
            if normalized not in seen:
                seen.add(normalized)
                items.append(normalized)
        return ",".join(items) if items else "none"

    # Embeddings, Chunking & Retrieval (Phase 3-4)
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = Field(default=384, ge=64, le=4096)
    EMBEDDING_DEVICE: str = "cpu"
    EMBEDDING_BATCH_SIZE: int = Field(default=32, ge=1, le=256)
    EMBEDDING_WARMUP_ON_STARTUP: bool = False
    CHUNK_TARGET_TOKENS: int = Field(default=800, ge=100, le=2000)
    CHUNK_OVERLAP_TOKENS: int = Field(default=150, ge=0, le=500)
    RETRIEVAL_TOP_K: int = Field(default=6, ge=1, le=20)
    RETRIEVAL_CANDIDATE_LIMIT: int = Field(default=15, ge=1, le=50)
    RETRIEVAL_RRF_K: int = Field(default=60, ge=1, le=200)
    RETRIEVAL_MIN_SEMANTIC_SCORE: float = Field(default=0.25, ge=0.0, le=1.0)
    RAG_HISTORY_MESSAGES: int = Field(default=6, ge=0, le=20)

    # Phase 5 Intelligent Document Operations (sized for Groq 8,000 TPM free tier)
    PHASE5_BATCH_MAX_CHARS: int = Field(default=18000, ge=200, le=50000)
    PHASE5_MAX_BATCHES_PER_DOC: int = Field(default=3, ge=1, le=20)
    PHASE5_LLM_MAX_TOKENS: int = Field(default=1600, ge=512, le=8192)

    # Phase 6 LangGraph Research Agent
    AGENT_MAX_ITERATIONS: int = Field(default=3, ge=1, le=6)
    AGENT_MAX_TOOL_CALLS: int = Field(default=12, ge=2, le=30)
    AGENT_RETRIEVAL_TOP_K: int = Field(default=6, ge=2, le=15)
    AGENT_MAX_EVIDENCE_ITEMS: int = Field(default=18, ge=4, le=40)

    @property
    def cors_origins_list(self) -> list[str]:
        """Return normalized list of allowed CORS origins."""
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @property
    def allowed_extensions_list(self) -> list[str]:
        """Return normalized list of supported file extensions."""
        return [ext.strip().lower() for ext in self.ALLOWED_EXTENSIONS.split(",") if ext.strip()]

    @property
    def max_upload_size_bytes(self) -> int:
        """Return maximum allowed upload size in bytes."""
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def upload_dir_path(self) -> Path:
        """Resolve temporary upload directory path."""
        return Path(self.UPLOAD_TEMP_DIR).resolve()

    @property
    def is_supabase_configured(self) -> bool:
        """Check whether Supabase connection credentials are provided."""
        return bool(self.SUPABASE_URL.strip() and (self.SUPABASE_SERVICE_ROLE_KEY.strip() or self.SUPABASE_ANON_KEY.strip()))

    @property
    def is_database_configured(self) -> bool:
        """Check whether PostgreSQL DATABASE_URL is provided."""
        return bool(self.DATABASE_URL.strip())

    @property
    def supabase_auth_key(self) -> str:
        """Return the available Supabase API key for auth verification."""
        return self.SUPABASE_SERVICE_ROLE_KEY.strip() or self.SUPABASE_ANON_KEY.strip()

    @property
    def is_groq_configured(self) -> bool:
        """Check whether Groq API key and model are configured."""
        return bool(self.GROQ_API_KEY.strip() and self.GROQ_MODEL.strip())

    @property
    def is_gemini_configured(self) -> bool:
        """Check whether Gemini API key and model are configured."""
        return bool(self.GEMINI_API_KEY.strip() and self.GEMINI_MODEL.strip())

    @property
    def is_openrouter_configured(self) -> bool:
        """Check whether OpenRouter API key is provided."""
        return bool(self.OPENROUTER_API_KEY.strip())

    @property
    def is_ollama_configured(self) -> bool:
        """Check whether a local Ollama base URL and model are configured."""
        return bool(self.OLLAMA_BASE_URL.strip() and self.OLLAMA_MODEL.strip())

    def is_provider_configured(self, provider: str) -> bool:
        """Check whether a named LLM provider has its required configuration."""
        normalized = (provider or "").strip().lower()
        if normalized == "groq":
            return self.is_groq_configured
        if normalized == "gemini":
            return self.is_gemini_configured
        if normalized == "openrouter":
            return self.is_openrouter_configured
        if normalized == "ollama":
            return self.is_ollama_configured
        return False

    def get_provider_model(self, provider: str) -> str:
        """Return the configured model name for the given LLM provider."""
        normalized = (provider or "").strip().lower()
        if normalized == "groq":
            return self.GROQ_MODEL.strip()
        if normalized == "gemini":
            return self.GEMINI_MODEL.strip() or "gemini-2.5-flash"
        if normalized == "openrouter":
            return self.OPENROUTER_MODEL.strip() or "meta-llama/llama-3.1-8b-instruct"
        if normalized == "ollama":
            return self.OLLAMA_MODEL.strip()
        return ""

    @property
    def active_llm_provider(self) -> str:
        """Return the normalized primary LLM provider identifier."""
        return self.LLM_PROVIDER

    @property
    def active_llm_fallback_providers(self) -> list[str]:
        """Return ordered deduplicated fallback providers excluding the primary provider."""
        raw_list = (self.LLM_FALLBACK_PROVIDERS or "").strip().lower()
        if raw_list == "none":
            return []
        if raw_list:
            candidates = [p.strip().lower() for p in raw_list.split(",") if p.strip()]
        elif self.LLM_FALLBACK_PROVIDER:
            candidates = [self.LLM_FALLBACK_PROVIDER.strip().lower()]
        else:
            return []

        result: list[str] = []
        seen: set[str] = {self.LLM_PROVIDER}
        for candidate in candidates:
            if candidate not in seen and candidate in _SUPPORTED_LLM_PROVIDERS:
                seen.add(candidate)
                result.append(candidate)
        return result

    @property
    def active_llm_fallback_provider(self) -> str | None:
        """Return the first configured fallback provider identifier, if enabled."""
        fallbacks = self.active_llm_fallback_providers
        return fallbacks[0] if fallbacks else None

    @property
    def active_llm_provider_chain(self) -> list[str]:
        """Return the ordered list of primary + fallback provider identifiers."""
        return [self.active_llm_provider, *self.active_llm_fallback_providers]

    @property
    def active_llm_model(self) -> str:
        """Return the primary provider's configured model, falling back through configured fallbacks."""
        primary_model = self.get_provider_model(self.active_llm_provider)
        if primary_model and self.is_provider_configured(self.active_llm_provider):
            return primary_model
        for fallback in self.active_llm_fallback_providers:
            if self.is_provider_configured(fallback):
                model = self.get_provider_model(fallback)
                if model:
                    return model
        if primary_model:
            return primary_model
        for fallback in self.active_llm_fallback_providers:
            model = self.get_provider_model(fallback)
            if model:
                return model
        return ""

    @property
    def is_llm_configured(self) -> bool:
        """Check whether at least one active or fallback LLM provider is configured."""
        return any(self.is_provider_configured(provider) for provider in self.active_llm_provider_chain)

    @property
    def effective_llm_timeout(self) -> float:
        """Return the unified request timeout in seconds for LLM calls."""
        return float(self.LLM_TIMEOUT)

    @property
    def effective_llm_temperature(self) -> float:
        """Return the default temperature for LLM chat completions."""
        if self.LLM_TEMPERATURE is not None:
            return float(self.LLM_TEMPERATURE)
        return float(self.OPENROUTER_TEMPERATURE)

    @property
    def effective_llm_max_tokens(self) -> int:
        """Return the default max_tokens for LLM chat completions."""
        if self.LLM_MAX_TOKENS is not None:
            return int(self.LLM_MAX_TOKENS)
        return int(self.OPENROUTER_MAX_TOKENS)


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
