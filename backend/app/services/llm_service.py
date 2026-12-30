"""Centralized LLM provider service supporting Groq (primary) and OpenRouter (fallback)."""

from abc import ABC, abstractmethod
from contextvars import ContextVar, Token
import json
import logging
import random
import re
from threading import Lock
import time
from typing import Any, Sequence, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.config import Settings

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.IGNORECASE | re.DOTALL)
_BEARER_SECRET_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{8,}", re.IGNORECASE)

_OPENROUTER_DEFAULT_MODEL = "meta-llama/llama-3.1-8b-instruct"
_GEMINI_DEFAULT_MODEL = "gemini-2.5-flash"
_GEMINI_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
_OLLAMA_DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
_OPENROUTER_REASONING_TAGS = ("nemotron", "deepseek-r1", "qwq", "thinking")
_MODEL_UNAVAILABLE_MARKERS = (
    "model_not_found",
    "model_decommissioned",
    "model_over_capacity",
    "decommissioned",
    "does not exist",
    "not found",
    "no longer supported",
    "model is unavailable",
)
_DAILY_QUOTA_MARKERS = (
    "free-models-per-day",
    "per day",
    "daily limit",
    "requests per day",
    "tokens per day",
    "rpd",
    "tpd",
)

_MAX_RETRY_DELAY_SECONDS = 4.0
_MIN_RETRY_DELAY_SECONDS = 0.25
_COOLDOWN_ERROR_CODES = frozenset({"model_unavailable", "auth_error", "service_unavailable"})

_REQUEST_ID_CTX: ContextVar[str] = ContextVar("llm_request_id", default="-")
_MODULE_CTX: ContextVar[str] = ContextVar("llm_module", default="llm")

_HTTP_CLIENT_LOCK = Lock()
_HTTP_CLIENTS: dict[tuple[str, float, float], httpx.Client] = {}

_COOLDOWN_LOCK = Lock()
_PROVIDER_COOLDOWNS: dict[tuple[str, str], tuple[float, str]] = {}
_RATE_LIMIT_SNAPSHOTS: dict[tuple[str, str], dict[str, str]] = {}


def _record_rate_limit_headers(provider_name: str, model_name: str, resp: httpx.Response) -> None:
    """Record non-sensitive remaining rate-limit counters when returned by the provider."""
    rem_req = resp.headers.get("x-ratelimit-remaining-requests")
    rem_tok = resp.headers.get("x-ratelimit-remaining-tokens")
    if rem_req is None and rem_tok is None:
        return
    with _COOLDOWN_LOCK:
        _RATE_LIMIT_SNAPSHOTS[(provider_name, model_name)] = {
            "remaining_requests": str(rem_req or ""),
            "remaining_tokens": str(rem_tok or ""),
        }


def get_rate_limit_snapshots() -> dict[str, dict[str, str]]:
    """Return safe copy of latest rate-limit header counters keyed by `provider:model`."""
    with _COOLDOWN_LOCK:
        return {f"{p}:{m}": dict(v) for (p, m), v in _RATE_LIMIT_SNAPSHOTS.items()}


def set_request_context(request_id: str | None = None, module: str | None = None) -> tuple[Token, Token]:
    """Attach non-sensitive correlation metadata to structured LLM telemetry logs."""
    rid_token = _REQUEST_ID_CTX.set((request_id or "-").strip() or "-")
    mod_token = _MODULE_CTX.set((module or "llm").strip() or "llm")
    return rid_token, mod_token


def reset_request_context(tokens: tuple[Token, Token]) -> None:
    """Restore previous request correlation context tokens."""
    rid_token, mod_token = tokens
    _REQUEST_ID_CTX.reset(rid_token)
    _MODULE_CTX.reset(mod_token)


def _get_pooled_http_client(
    base_url: str,
    timeout_seconds: float,
    connect_timeout_seconds: float = 10.0,
) -> httpx.Client:
    """Return a shared keep-alive httpx.Client for `(base_url, timeout, connect_timeout)`."""
    read_timeout = round(float(timeout_seconds), 1)
    connect_timeout = round(min(float(connect_timeout_seconds), read_timeout), 1)
    key = (base_url.rstrip("/"), read_timeout, connect_timeout)
    with _HTTP_CLIENT_LOCK:
        client = _HTTP_CLIENTS.get(key)
        if client is None or client.is_closed:
            timeout = httpx.Timeout(read_timeout, connect=connect_timeout)
            client = httpx.Client(
                timeout=timeout,
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10, keepalive_expiry=30.0),
            )
            _HTTP_CLIENTS[key] = client
        return client


def close_http_clients() -> None:
    """Close all pooled LLM HTTP clients (called during FastAPI shutdown)."""
    with _HTTP_CLIENT_LOCK:
        for client in _HTTP_CLIENTS.values():
            try:
                client.close()
            except Exception:
                pass
        _HTTP_CLIENTS.clear()


def _record_cooldown(provider_name: str, model_name: str, reason: str, cooldown_seconds: float) -> None:
    if cooldown_seconds <= 0:
        return
    expires_at = time.monotonic() + cooldown_seconds
    with _COOLDOWN_LOCK:
        _PROVIDER_COOLDOWNS[(provider_name, model_name)] = (expires_at, reason)


def _clear_cooldown(provider_name: str, model_name: str) -> None:
    with _COOLDOWN_LOCK:
        _PROVIDER_COOLDOWNS.pop((provider_name, model_name), None)


def get_provider_cooldown_reason(provider_name: str, model_name: str) -> str | None:
    """Return active cooldown reason if `(provider, model)` recently hit a permanent failure."""
    key = (provider_name, model_name)
    now = time.monotonic()
    with _COOLDOWN_LOCK:
        entry = _PROVIDER_COOLDOWNS.get(key)
        if entry is None:
            return None
        expires_at, reason = entry
        if now >= expires_at:
            _PROVIDER_COOLDOWNS.pop(key, None)
            return None
        return reason


def reset_provider_cooldowns() -> None:
    """Clear all in-memory provider cooldown and rate-limit snapshot entries."""
    with _COOLDOWN_LOCK:
        _PROVIDER_COOLDOWNS.clear()
        _RATE_LIMIT_SNAPSHOTS.clear()


def _extract_usage_fields(resp: httpx.Response) -> dict[str, int]:
    """Extract non-sensitive token usage counts when returned by the provider."""
    try:
        usage = resp.json().get("usage")
        if isinstance(usage, dict):
            return {
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or 0),
            }
    except Exception:
        pass
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


class LLMServiceError(Exception):
    """Raised when an LLM request fails across all configured providers."""

    def __init__(
        self,
        message: str,
        status_code: int = 502,
        *,
        provider: str | None = None,
        error_code: str | None = None,
        retryable: bool = False,
        fallback_eligible: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.provider = provider
        self.error_code = error_code
        self.retryable = retryable
        self.fallback_eligible = fallback_eligible


def _sanitize_text(text: str, secrets: Sequence[str] = ()) -> str:
    """Redact API keys and bearer tokens from logs or user-facing error strings."""
    cleaned = str(text or "")
    for secret in secrets:
        s = (secret or "").strip()
        if s and len(s) >= 6:
            cleaned = cleaned.replace(s, "[REDACTED]")
    cleaned = _BEARER_SECRET_RE.sub(r"\1[REDACTED]", cleaned)
    return cleaned.strip()


def _extract_error_info(resp: httpx.Response, secrets: Sequence[str] = ()) -> tuple[str, str]:
    """Extract sanitized `(error_message, error_code)` from an HTTP error response."""
    message = ""
    code = ""
    try:
        data = resp.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                message = str(err.get("message") or "")
                code = str(err.get("code") or err.get("type") or "")
            elif err:
                message = str(err)
            elif data.get("message"):
                message = str(data.get("message"))
    except Exception:
        pass
    return _sanitize_text(message, secrets), _sanitize_text(code, secrets).lower()


def _compute_retry_delay(resp: httpx.Response | None, attempt: int) -> float:
    """Compute bounded exponential backoff with jitter, honoring exact Retry-After when present."""
    if resp is not None:
        retry_after_raw = resp.headers.get("retry-after")
        if retry_after_raw:
            try:
                parsed = float(retry_after_raw.strip())
                return min(max(parsed, _MIN_RETRY_DELAY_SECONDS), _MAX_RETRY_DELAY_SECONDS)
            except ValueError:
                pass
    base = min(0.5 * (2**attempt), _MAX_RETRY_DELAY_SECONDS)
    jitter = random.uniform(0.8, 1.2)
    return min(max(base * jitter, _MIN_RETRY_DELAY_SECONDS), _MAX_RETRY_DELAY_SECONDS)


def _is_model_unavailable(error_message: str, error_code: str) -> bool:
    combined = f"{error_code} {error_message}".lower()
    return any(marker in combined for marker in _MODEL_UNAVAILABLE_MARKERS)


def _is_daily_quota_error(error_message: str, error_code: str) -> bool:
    combined = f"{error_code} {error_message}".lower()
    return any(marker in combined for marker in _DAILY_QUOTA_MARKERS)


def _extract_choice_fields(
    resp: httpx.Response,
    provider_name: str,
    default_model: str,
    secrets: Sequence[str],
) -> tuple[str, str, str | None, bool]:
    """Parse OpenAI-compatible chat completion JSON into `(content, model_used, finish_reason, has_reasoning)`."""
    try:
        data = resp.json()
    except ValueError as exc:
        logger.warning("Non-JSON response received from %s.", provider_name)
        raise LLMServiceError(
            f"Received an invalid response format from {provider_name}.",
            status_code=502,
            provider=provider_name,
            error_code="invalid_json_envelope",
            retryable=False,
            fallback_eligible=True,
        ) from exc

    if isinstance(data, dict) and data.get("error"):
        err_obj = data["error"]
        raw_err_msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
        err_msg = _sanitize_text(str(raw_err_msg or ""), secrets)
        logger.warning("%s returned embedded error payload: %s", provider_name, err_msg)
        raise LLMServiceError(
            f"{provider_name} returned an error: {err_msg or 'unknown error'}",
            status_code=502,
            provider=provider_name,
            error_code="embedded_provider_error",
            retryable=False,
            fallback_eligible=True,
        )

    try:
        choice = data["choices"][0]
        message = choice["message"]
        raw_content = message.get("content")
        if isinstance(raw_content, list):
            text_parts = [
                str(part.get("text") or "")
                for part in raw_content
                if isinstance(part, dict)
            ]
            content_str = "".join(text_parts).strip()
        elif raw_content is None:
            content_str = ""
        else:
            content_str = str(raw_content).strip()
        finish_reason = choice.get("finish_reason")
        has_reasoning = bool(message.get("reasoning"))
        model_str = str(data.get("model") or default_model)
        return content_str, model_str, finish_reason, has_reasoning
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        logger.warning("Malformed %s response structure.", provider_name)
        raise LLMServiceError(
            f"Received an invalid response format from {provider_name}.",
            status_code=502,
            provider=provider_name,
            error_code="malformed_response_structure",
            retryable=False,
            fallback_eligible=True,
        ) from exc


class BaseLLMProvider(ABC):
    """Common interface for OpenAI-compatible LLM providers with isolated configuration."""

    name: str
    display_name: str

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    @abstractmethod
    def api_key(self) -> str:
        """Return the provider's API key (never log this)."""

    @property
    @abstractmethod
    def base_url(self) -> str:
        """Return the provider's normalized API base URL."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the configured model identifier for this provider."""

    @property
    def endpoint(self) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"

    @property
    def timeout_seconds(self) -> float:
        return self.settings.effective_llm_timeout

    @property
    def connect_timeout_seconds(self) -> float:
        return min(10.0, self.timeout_seconds)

    @property
    def max_retries(self) -> int:
        return max(0, int(self.settings.LLM_MAX_RETRIES))

    def _secrets(self) -> tuple[str, ...]:
        items = [
            self.api_key,
            self.settings.GROQ_API_KEY,
            self.settings.GEMINI_API_KEY,
            self.settings.OPENROUTER_API_KEY,
        ]
        return tuple(s for s in items if s and s.strip())

    def is_configured(self) -> bool:
        return bool(self.api_key.strip() and self.model_name.strip())

    @abstractmethod
    def validate_config(self) -> None:
        """Raise LLMServiceError(503, fallback_eligible=True) if required settings are missing."""

    def build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key.strip():
            headers["Authorization"] = f"Bearer {self.api_key.strip()}"
        return headers

    def build_payload(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

    def reduced_budget_tokens(self, resp: httpx.Response, body: dict[str, Any], effective_max_tokens: int) -> int | None:
        """Optional provider hook to retry once with a smaller max_tokens budget."""
        del resp, body, effective_max_tokens
        return None

    def build_empty_content_retry_payload(
        self,
        payload: dict[str, Any],
        effective_max_tokens: int,
        finish_reason: str | None,
        has_reasoning: bool,
    ) -> dict[str, Any] | None:
        """Optional provider hook to retry once when response content is empty due to length/reasoning."""
        if has_reasoning or finish_reason == "length":
            return {
                **payload,
                "max_tokens": max(effective_max_tokens, 2048),
            }
        return None

    @abstractmethod
    def classify_http_error(self, resp: httpx.Response) -> LLMServiceError:
        """Translate a non-2xx provider HTTP response into a sanitized LLMServiceError."""

    def _post_once(
        self,
        body: dict[str, Any],
        headers: dict[str, str],
        http_client: httpx.Client | None,
    ) -> httpx.Response:
        if http_client is not None:
            return http_client.post(self.endpoint, headers=headers, json=body)
        pooled = _get_pooled_http_client(
            self.base_url,
            self.timeout_seconds,
            connect_timeout_seconds=self.connect_timeout_seconds,
        )
        return pooled.post(self.endpoint, headers=headers, json=body)

    def _execute_request(
        self,
        body: dict[str, Any],
        headers: dict[str, str],
        effective_max_tokens: int,
        http_client: httpx.Client | None,
    ) -> tuple[httpx.Response, int]:
        """Send one logical request with bounded retries, jitter, and pooled HTTP keep-alive."""
        max_retries = self.max_retries
        secrets = self._secrets()
        budget_retried = False
        current_body = body

        for attempt in range(max_retries + 1):
            try:
                resp = self._post_once(current_body, headers, http_client)
            except httpx.TimeoutException as exc:
                logger.warning(
                    "llm_event=timeout request_id=%s module=%s provider=%s model=%s attempt=%s/%s",
                    _REQUEST_ID_CTX.get(),
                    _MODULE_CTX.get(),
                    self.name,
                    self.model_name,
                    attempt + 1,
                    max_retries + 1,
                )
                if attempt < max_retries:
                    delay = _compute_retry_delay(None, attempt)
                    time.sleep(delay)
                    continue
                raise LLMServiceError(
                    f"The {self.display_name} AI model timed out while generating a response. Please try again.",
                    status_code=504,
                    provider=self.name,
                    error_code="timeout",
                    retryable=True,
                    fallback_eligible=True,
                ) from exc
            except httpx.ConnectError as exc:
                logger.warning(
                    "llm_event=connect_error request_id=%s module=%s provider=%s model=%s attempt=%s/%s",
                    _REQUEST_ID_CTX.get(),
                    _MODULE_CTX.get(),
                    self.name,
                    self.model_name,
                    attempt + 1,
                    max_retries + 1,
                )
                if attempt < max_retries:
                    delay = _compute_retry_delay(None, attempt)
                    time.sleep(delay)
                    continue
                raise LLMServiceError(
                    f"Unable to connect to the {self.display_name} AI service.",
                    status_code=503,
                    provider=self.name,
                    error_code="service_unavailable",
                    retryable=False,
                    fallback_eligible=True,
                ) from exc
            except httpx.HTTPError as exc:
                logger.warning(
                    "llm_event=network_error request_id=%s module=%s provider=%s model=%s attempt=%s/%s exc=%s",
                    _REQUEST_ID_CTX.get(),
                    _MODULE_CTX.get(),
                    self.name,
                    self.model_name,
                    attempt + 1,
                    max_retries + 1,
                    exc.__class__.__name__,
                )
                if attempt < max_retries:
                    delay = _compute_retry_delay(None, attempt)
                    time.sleep(delay)
                    continue
                raise LLMServiceError(
                    f"Unable to connect to the {self.display_name} AI service.",
                    status_code=502,
                    provider=self.name,
                    error_code="network_error",
                    retryable=True,
                    fallback_eligible=True,
                ) from exc

            if resp.status_code < 400:
                _record_rate_limit_headers(self.name, self.model_name, resp)
                return resp, attempt

            # Optional single reduced-token retry (e.g., OpenRouter HTTP 402 budget limit)
            if not budget_retried:
                reduced = self.reduced_budget_tokens(resp, current_body, effective_max_tokens)
                if reduced is not None:
                    budget_retried = True
                    logger.info(
                        "llm_event=budget_retry request_id=%s module=%s provider=%s status=%s from_tokens=%s to_tokens=%s",
                        _REQUEST_ID_CTX.get(),
                        _MODULE_CTX.get(),
                        self.name,
                        resp.status_code,
                        current_body.get("max_tokens"),
                        reduced,
                    )
                    current_body = {**current_body, "max_tokens": reduced}
                    resp = self._post_once(current_body, headers, http_client)
                    if resp.status_code < 400:
                        return resp, attempt + 1

            err = self.classify_http_error(resp)
            _record_rate_limit_headers(self.name, self.model_name, resp)
            retry_after_header = resp.headers.get("retry-after")
            retry_after_seconds: float | None = None
            if retry_after_header:
                try:
                    retry_after_seconds = float(retry_after_header.strip())
                except ValueError:
                    retry_after_seconds = None
            retry_after_too_long = bool(
                retry_after_seconds is not None
                and err.error_code == "rate_limit"
                and retry_after_seconds > _MAX_RETRY_DELAY_SECONDS
            )
            if err.retryable and not retry_after_too_long and attempt < max_retries:
                delay = _compute_retry_delay(resp, attempt)
                logger.info(
                    "llm_event=retry request_id=%s module=%s provider=%s model=%s status=%s code=%s attempt=%s/%s delay_s=%.2f",
                    _REQUEST_ID_CTX.get(),
                    _MODULE_CTX.get(),
                    self.name,
                    self.model_name,
                    resp.status_code,
                    err.error_code or "unknown",
                    attempt + 1,
                    max_retries + 1,
                    delay,
                )
                time.sleep(delay)
                continue

            # Ensure sanitized error message before raising
            err.args = (_sanitize_text(str(err), secrets),)
            if retry_after_seconds is not None:
                err.retry_after_seconds = retry_after_seconds  # type: ignore[attr-defined]
            raise err

        raise LLMServiceError(
            f"{self.display_name} request failed after bounded retries.",
            status_code=502,
            provider=self.name,
            error_code="retries_exhausted",
            retryable=False,
            fallback_eligible=True,
        )

    def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        http_client: httpx.Client | None = None,
    ) -> tuple[str, str]:
        """Execute a chat completion against this provider and return `(content, model_used)`."""
        self.validate_config()
        headers = self.build_headers()
        payload = self.build_payload(messages=messages, temperature=temperature, max_tokens=max_tokens)
        secrets = self._secrets()
        started = time.perf_counter()

        response, retries_used = self._execute_request(
            body=payload,
            headers=headers,
            effective_max_tokens=max_tokens,
            http_client=http_client,
        )
        content, model_used, finish_reason, has_reasoning = _extract_choice_fields(
            response, self.display_name, self.model_name, secrets
        )

        if not content:
            retry_payload = self.build_empty_content_retry_payload(
                payload=payload,
                effective_max_tokens=max_tokens,
                finish_reason=finish_reason,
                has_reasoning=has_reasoning,
            )
            if retry_payload is not None:
                logger.info(
                    "llm_event=empty_content_retry request_id=%s module=%s provider=%s finish_reason=%s has_reasoning=%s",
                    _REQUEST_ID_CTX.get(),
                    _MODULE_CTX.get(),
                    self.name,
                    finish_reason,
                    has_reasoning,
                )
                response, extra_retries = self._execute_request(
                    body=retry_payload,
                    headers=headers,
                    effective_max_tokens=int(retry_payload.get("max_tokens") or max_tokens),
                    http_client=http_client,
                )
                retries_used += extra_retries + 1
                content, model_used, _, _ = _extract_choice_fields(
                    response, self.display_name, self.model_name, secrets
                )

        if not content:
            raise LLMServiceError(
                f"The {self.display_name} AI model returned an empty response.",
                status_code=502,
                provider=self.name,
                error_code="empty_response",
                retryable=False,
                fallback_eligible=True,
            )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        usage = _extract_usage_fields(response)
        logger.info(
            "llm_event=completion request_id=%s module=%s provider=%s model=%s latency_ms=%.1f retries=%s "
            "prompt_tokens=%s completion_tokens=%s total_tokens=%s",
            _REQUEST_ID_CTX.get(),
            _MODULE_CTX.get(),
            self.name,
            model_used,
            elapsed_ms,
            retries_used,
            usage["prompt_tokens"],
            usage["completion_tokens"],
            usage["total_tokens"],
        )
        return content, model_used


class GroqProvider(BaseLLMProvider):
    """Groq OpenAI-compatible chat completions provider."""

    name = "groq"
    display_name = "Groq"

    def __init__(self, settings: Settings, model_override: str | None = None) -> None:
        super().__init__(settings)
        self._model_override = (model_override or "").strip() or None

    @property
    def api_key(self) -> str:
        return self.settings.GROQ_API_KEY.strip()

    @property
    def base_url(self) -> str:
        return self.settings.GROQ_BASE_URL.strip() or "https://api.groq.com/openai/v1"

    @property
    def model_name(self) -> str:
        return self._model_override or self.settings.GROQ_MODEL.strip()

    def validate_config(self) -> None:
        if not self.api_key:
            raise LLMServiceError(
                "Groq API key is not configured on the server.",
                status_code=503,
                provider=self.name,
                error_code="missing_api_key",
                retryable=False,
                fallback_eligible=True,
            )
        if not self.model_name:
            raise LLMServiceError(
                "Groq model is not configured on the server. Set GROQ_MODEL to an active model for your account.",
                status_code=503,
                provider=self.name,
                error_code="missing_model",
                retryable=False,
                fallback_eligible=True,
            )

    def classify_http_error(self, resp: httpx.Response) -> LLMServiceError:
        err_detail, err_code = _extract_error_info(resp, self._secrets())
        status = resp.status_code

        if status in (401, 403):
            logger.warning("Groq authentication rejected (HTTP %s).", status)
            return LLMServiceError(
                "Groq API authentication failed. Verify GROQ_API_KEY.",
                status_code=502,
                provider=self.name,
                error_code="auth_error",
                retryable=False,
                fallback_eligible=True,
            )
        if status == 404 or (status == 400 and _is_model_unavailable(err_detail, err_code)):
            logger.warning("Groq model unavailable (HTTP %s, model=%s).", status, self.model_name)
            return LLMServiceError(
                f"Configured Groq model '{self.model_name}' is unavailable. Verify GROQ_MODEL.",
                status_code=502,
                provider=self.name,
                error_code="model_unavailable",
                retryable=False,
                fallback_eligible=True,
            )
        if status == 429:
            if _is_daily_quota_error(err_detail, err_code):
                logger.warning("Groq daily quota exhausted (HTTP 429, model=%s).", self.model_name)
                return LLMServiceError(
                    "Groq daily quota limit reached. Please wait for reset or use the configured fallback provider.",
                    status_code=429,
                    provider=self.name,
                    error_code="quota_exhausted",
                    retryable=False,
                    fallback_eligible=True,
                )
            logger.warning("Groq rate limit reached (HTTP 429, model=%s).", self.model_name)
            return LLMServiceError(
                "Groq rate limit reached. Please wait a moment and try again.",
                status_code=429,
                provider=self.name,
                error_code="rate_limit",
                retryable=True,
                fallback_eligible=True,
            )
        if status >= 500:
            logger.warning("Groq upstream server error (HTTP %s).", status)
            return LLMServiceError(
                f"Groq service returned an error (HTTP {status}).",
                status_code=502 if status != 504 else 504,
                provider=self.name,
                error_code=f"http_{status}",
                retryable=True,
                fallback_eligible=True,
            )
        logger.warning("Groq rejected request (HTTP %s).", status)
        return LLMServiceError(
            f"Groq service returned an error (HTTP {status}).",
            status_code=502,
            provider=self.name,
            error_code=err_code or f"http_{status}",
            retryable=False,
            fallback_eligible=False,
        )


class OpenRouterProvider(BaseLLMProvider):
    """OpenRouter OpenAI-compatible chat completions provider."""

    name = "openrouter"
    display_name = "OpenRouter"

    @property
    def api_key(self) -> str:
        return self.settings.OPENROUTER_API_KEY.strip()

    @property
    def base_url(self) -> str:
        return self.settings.OPENROUTER_BASE_URL.strip() or "https://openrouter.ai/api/v1"

    @property
    def model_name(self) -> str:
        return self.settings.OPENROUTER_MODEL.strip() or _OPENROUTER_DEFAULT_MODEL

    def validate_config(self) -> None:
        if not self.api_key:
            raise LLMServiceError(
                "OpenRouter API key is not configured on the server.",
                status_code=503,
                provider=self.name,
                error_code="missing_api_key",
                retryable=False,
                fallback_eligible=True,
            )

    def build_headers(self) -> dict[str, str]:
        return {
            **super().build_headers(),
            "HTTP-Referer": self.settings.OPENROUTER_APP_URL,
            "X-Title": self.settings.OPENROUTER_APP_TITLE,
        }

    def build_payload(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        payload = super().build_payload(messages=messages, temperature=temperature, max_tokens=max_tokens)
        lower_model = self.model_name.lower()
        if any(tag in lower_model for tag in _OPENROUTER_REASONING_TAGS):
            payload["reasoning"] = {"enabled": False}
        return payload

    def reduced_budget_tokens(
        self,
        resp: httpx.Response,
        body: dict[str, Any],
        effective_max_tokens: int,
    ) -> int | None:
        req_tokens = int(body.get("max_tokens") or effective_max_tokens)
        if resp.status_code == 402 and req_tokens > 600:
            return min(req_tokens // 2, 700)
        return None

    def build_empty_content_retry_payload(
        self,
        payload: dict[str, Any],
        effective_max_tokens: int,
        finish_reason: str | None,
        has_reasoning: bool,
    ) -> dict[str, Any] | None:
        if has_reasoning or finish_reason == "length":
            return {
                **payload,
                "reasoning": {"enabled": False},
                "max_tokens": max(effective_max_tokens, 2048),
            }
        return None

    def classify_http_error(self, resp: httpx.Response) -> LLMServiceError:
        err_detail, err_code = _extract_error_info(resp, self._secrets())
        status = resp.status_code

        if status in (401, 403):
            logger.warning("OpenRouter authentication rejected (HTTP %s).", status)
            return LLMServiceError(
                "OpenRouter API authentication failed. Verify OPENROUTER_API_KEY.",
                status_code=502,
                provider=self.name,
                error_code="auth_error",
                retryable=False,
                fallback_eligible=True,
            )
        if status == 402:
            logger.warning("OpenRouter returned HTTP 402 (insufficient credits for token budget).")
            return LLMServiceError(
                "OpenRouter credit limit reached for this request. Reduce max_tokens or add credits.",
                status_code=402,
                provider=self.name,
                error_code="credit_limit",
                retryable=False,
                fallback_eligible=True,
            )
        if status == 404 or (status == 400 and _is_model_unavailable(err_detail, err_code)):
            logger.warning("OpenRouter model unavailable (HTTP %s, model=%s).", status, self.model_name)
            return LLMServiceError(
                f"Configured OpenRouter model '{self.model_name}' is unavailable. Verify OPENROUTER_MODEL.",
                status_code=502,
                provider=self.name,
                error_code="model_unavailable",
                retryable=False,
                fallback_eligible=True,
            )
        if status == 429:
            if "free-models-per-day" in err_detail.lower() or _is_daily_quota_error(err_detail, err_code):
                logger.warning("OpenRouter free-models-per-day quota exhausted (HTTP 429).")
                return LLMServiceError(
                    "OpenRouter daily free-model limit reached (50 requests/day). "
                    "Wait until the daily UTC reset, add OpenRouter credits, or switch OPENROUTER_MODEL.",
                    status_code=429,
                    provider=self.name,
                    error_code="quota_exhausted",
                    retryable=False,
                    fallback_eligible=True,
                )
            logger.warning("OpenRouter rate limit reached.")
            return LLMServiceError(
                "OpenRouter rate limit reached. Please wait a moment and try again.",
                status_code=429,
                provider=self.name,
                error_code="rate_limit",
                retryable=True,
                fallback_eligible=True,
            )
        if status >= 500:
            logger.warning("OpenRouter returned HTTP %s.", status)
            return LLMServiceError(
                f"OpenRouter service returned an error (HTTP {status}).",
                status_code=502 if status != 504 else 504,
                provider=self.name,
                error_code=f"http_{status}",
                retryable=True,
                fallback_eligible=True,
            )
        logger.warning("OpenRouter returned HTTP %s.", status)
        return LLMServiceError(
            f"OpenRouter service returned an error (HTTP {status}).",
            status_code=502,
            provider=self.name,
            error_code=err_code or f"http_{status}",
            retryable=False,
            fallback_eligible=False,
        )


class GeminiProvider(BaseLLMProvider):
    """Google Gemini OpenAI-compatible chat completions provider (free-tier friendly)."""

    name = "gemini"
    display_name = "Gemini"

    @property
    def api_key(self) -> str:
        return self.settings.GEMINI_API_KEY.strip()

    @property
    def base_url(self) -> str:
        return self.settings.GEMINI_BASE_URL.strip() or _GEMINI_DEFAULT_BASE_URL

    @property
    def model_name(self) -> str:
        return self.settings.GEMINI_MODEL.strip() or _GEMINI_DEFAULT_MODEL

    def validate_config(self) -> None:
        if not self.api_key:
            raise LLMServiceError(
                "Gemini API key is not configured on the server.",
                status_code=503,
                provider=self.name,
                error_code="missing_api_key",
                retryable=False,
                fallback_eligible=True,
            )
        if not self.model_name:
            raise LLMServiceError(
                "Gemini model is not configured on the server. Set GEMINI_MODEL to an active model.",
                status_code=503,
                provider=self.name,
                error_code="missing_model",
                retryable=False,
                fallback_eligible=True,
            )

    def classify_http_error(self, resp: httpx.Response) -> LLMServiceError:
        err_detail, err_code = _extract_error_info(resp, self._secrets())
        status = resp.status_code

        if status in (401, 403):
            logger.warning("Gemini authentication rejected (HTTP %s).", status)
            return LLMServiceError(
                "Gemini API authentication failed. Verify GEMINI_API_KEY.",
                status_code=502,
                provider=self.name,
                error_code="auth_error",
                retryable=False,
                fallback_eligible=True,
            )
        if status == 404 or (status == 400 and _is_model_unavailable(err_detail, err_code)):
            logger.warning("Gemini model unavailable (HTTP %s, model=%s).", status, self.model_name)
            return LLMServiceError(
                f"Configured Gemini model '{self.model_name}' is unavailable. Verify GEMINI_MODEL.",
                status_code=502,
                provider=self.name,
                error_code="model_unavailable",
                retryable=False,
                fallback_eligible=True,
            )
        if status == 429:
            if _is_daily_quota_error(err_detail, err_code) or "quota" in err_detail.lower():
                logger.warning("Gemini daily quota exhausted (HTTP 429, model=%s).", self.model_name)
                return LLMServiceError(
                    "Gemini quota limit reached. Falling back to the next configured provider.",
                    status_code=429,
                    provider=self.name,
                    error_code="quota_exhausted",
                    retryable=False,
                    fallback_eligible=True,
                )
            logger.warning("Gemini rate limit reached (HTTP 429, model=%s).", self.model_name)
            return LLMServiceError(
                "Gemini rate limit reached. Please wait a moment and try again.",
                status_code=429,
                provider=self.name,
                error_code="rate_limit",
                retryable=True,
                fallback_eligible=True,
            )
        if status >= 500:
            logger.warning("Gemini upstream server error (HTTP %s).", status)
            return LLMServiceError(
                f"Gemini service returned an error (HTTP {status}).",
                status_code=502 if status != 504 else 504,
                provider=self.name,
                error_code=f"http_{status}",
                retryable=True,
                fallback_eligible=True,
            )
        logger.warning("Gemini rejected request (HTTP %s).", status)
        return LLMServiceError(
            f"Gemini service returned an error (HTTP {status}).",
            status_code=502,
            provider=self.name,
            error_code=err_code or f"http_{status}",
            retryable=False,
            fallback_eligible=False,
        )


class OllamaProvider(BaseLLMProvider):
    """Local Ollama OpenAI-compatible provider (optional offline last-resort fallback)."""

    name = "ollama"
    display_name = "Ollama"

    @property
    def api_key(self) -> str:
        return ""

    @property
    def base_url(self) -> str:
        return self.settings.OLLAMA_BASE_URL.strip() or _OLLAMA_DEFAULT_BASE_URL

    @property
    def model_name(self) -> str:
        return self.settings.OLLAMA_MODEL.strip()

    @property
    def timeout_seconds(self) -> float:
        return float(self.settings.OLLAMA_TIMEOUT_SECONDS)

    @property
    def connect_timeout_seconds(self) -> float:
        return float(self.settings.OLLAMA_CONNECT_TIMEOUT_SECONDS)

    @property
    def max_retries(self) -> int:
        # Fail fast if local Ollama is stopped or overloaded instead of stalling requests.
        return 0

    def is_configured(self) -> bool:
        return bool(self.base_url.strip() and self.model_name.strip())

    def validate_config(self) -> None:
        if not self.model_name:
            raise LLMServiceError(
                "Ollama model is not configured. Set OLLAMA_MODEL (e.g., qwen2.5:3b) to enable local fallback.",
                status_code=503,
                provider=self.name,
                error_code="missing_model",
                retryable=False,
                fallback_eligible=True,
            )

    def build_payload(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        payload = super().build_payload(messages=messages, temperature=temperature, max_tokens=max_tokens)
        payload["options"] = {"num_ctx": int(self.settings.OLLAMA_NUM_CTX)}
        return payload

    def classify_http_error(self, resp: httpx.Response) -> LLMServiceError:
        err_detail, err_code = _extract_error_info(resp, self._secrets())
        status = resp.status_code
        if status == 404 or (status == 400 and _is_model_unavailable(err_detail, err_code)):
            logger.warning("Ollama model unavailable (HTTP %s, model=%s).", status, self.model_name)
            return LLMServiceError(
                f"Configured Ollama model '{self.model_name}' is not installed locally. Run 'ollama pull {self.model_name}'.",
                status_code=502,
                provider=self.name,
                error_code="model_unavailable",
                retryable=False,
                fallback_eligible=True,
            )
        if status >= 500:
            logger.warning("Ollama server error (HTTP %s).", status)
            return LLMServiceError(
                f"Ollama service returned an error (HTTP {status}).",
                status_code=502 if status != 504 else 504,
                provider=self.name,
                error_code=f"http_{status}",
                retryable=False,
                fallback_eligible=True,
            )
        logger.warning("Ollama rejected request (HTTP %s).", status)
        return LLMServiceError(
            f"Ollama service returned an error (HTTP {status}).",
            status_code=502,
            provider=self.name,
            error_code=err_code or f"http_{status}",
            retryable=False,
            fallback_eligible=False,
        )


def _create_provider(provider_name: str, settings: Settings) -> BaseLLMProvider:
    normalized = (provider_name or "").strip().lower()
    if normalized == "groq":
        return GroqProvider(settings)
    if normalized == "gemini":
        return GeminiProvider(settings)
    if normalized == "openrouter":
        return OpenRouterProvider(settings)
    if normalized == "ollama":
        return OllamaProvider(settings)
    raise LLMServiceError(
        f"Unsupported LLM provider '{normalized}'.",
        status_code=500,
        error_code="unsupported_provider",
    )


def build_provider_chain(settings: Settings) -> list[BaseLLMProvider]:
    """Build ordered, deduplicated provider chain (primary -> optional Groq fallback model -> fallback list)."""
    chain: list[BaseLLMProvider] = []
    seen_targets: set[tuple[str, str]] = set()

    def _add(provider: BaseLLMProvider) -> None:
        key = (provider.name, provider.model_name)
        if key not in seen_targets:
            seen_targets.add(key)
            chain.append(provider)

    primary = _create_provider(settings.active_llm_provider, settings)
    _add(primary)

    # Optional independent secondary Groq model (verified independent quota bucket on Groq)
    if settings.active_llm_provider == "groq" and settings.GROQ_FALLBACK_MODEL.strip():
        _add(GroqProvider(settings, model_override=settings.GROQ_FALLBACK_MODEL.strip()))

    for fallback_name in settings.active_llm_fallback_providers:
        if fallback_name == settings.active_llm_provider:
            continue
        _add(_create_provider(fallback_name, settings))
        if fallback_name == "groq" and settings.GROQ_FALLBACK_MODEL.strip():
            _add(GroqProvider(settings, model_override=settings.GROQ_FALLBACK_MODEL.strip()))

    return chain


def _find_next_configured_provider(
    provider_chain: list[BaseLLMProvider],
    current_idx: int,
) -> BaseLLMProvider | None:
    """Return the next configured provider after `current_idx`, skipping unconfigured entries."""
    for candidate in provider_chain[current_idx + 1 :]:
        if candidate.is_configured():
            return candidate
    return None


def get_active_model(settings: Settings) -> str:
    """Return the active default model identifier for metadata/fallback display."""
    return settings.active_llm_model


# Task-specific temperature and output-token budgets tuned for accuracy + Groq 8,000 TPM buckets.
TASK_LLM_PRESETS: dict[str, tuple[float, int]] = {
    "rag_chat": (0.15, 1600),
    "rag_conversational": (0.4, 800),
    "summary_short": (0.1, 1200),
    "summary_detailed": (0.1, 2600),
    "summary_section_wise": (0.1, 2800),
    "summary_map": (0.1, 1600),
    "comparison_extract": (0.05, 1800),
    "comparison_synthesize": (0.1, 2800),
    "study_generate": (0.2, 2400),
    "research_map": (0.05, 2200),
    "research_synthesize": (0.1, 3000),
    "agent_plan": (0.1, 1400),
    "agent_eval": (0.05, 1200),
    "agent_report": (0.1, 2600),
}


def get_task_llm_params(task_name: str, settings: Settings) -> tuple[float, int]:
    """Return `(temperature, max_tokens)` for a named AI task while respecting explicit env overrides."""
    default_temp, default_max = TASK_LLM_PRESETS.get(
        task_name,
        (settings.effective_llm_temperature, settings.PHASE5_LLM_MAX_TOKENS),
    )
    temp = settings.LLM_TEMPERATURE if settings.LLM_TEMPERATURE is not None else default_temp
    # On paid non-free OpenRouter fallback configurations, respect explicit OPENROUTER_MAX_TOKENS cap only when user set LLM_MAX_TOKENS
    max_tok = settings.LLM_MAX_TOKENS if settings.LLM_MAX_TOKENS is not None else default_max
    return float(temp), int(max_tok)


def generate_chat_completion(
    messages: list[dict[str, str]],
    settings: Settings,
    http_client: httpx.Client | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> tuple[str, str]:
    """Generate a chat completion via the primary provider with bounded retries, cooldown, and fallback."""
    effective_temperature = settings.effective_llm_temperature if temperature is None else temperature
    effective_max_tokens = settings.effective_llm_max_tokens if max_tokens is None else max_tokens
    provider_chain = build_provider_chain(settings)
    use_cooldown = http_client is None and settings.LLM_COOLDOWN_SECONDS > 0

    last_error: LLMServiceError | None = None
    fallback_reason: str | None = None

    for idx, provider in enumerate(provider_chain):
        next_provider = provider_chain[idx + 1] if idx + 1 < len(provider_chain) else None
        next_configured = _find_next_configured_provider(provider_chain, idx)

        # Skip unconfigured non-primary providers so a missing optional key never blocks later fallbacks.
        if idx > 0 and not provider.is_configured():
            logger.info(
                "llm_event=fallback_skip_unconfigured request_id=%s module=%s provider=%s",
                _REQUEST_ID_CTX.get(),
                _MODULE_CTX.get(),
                provider.name,
            )
            continue

        if use_cooldown and next_configured is not None:
            cooldown_reason = get_provider_cooldown_reason(provider.name, provider.model_name)
            if cooldown_reason is not None:
                fallback_reason = f"cooldown:{cooldown_reason}"
                logger.info(
                    "llm_event=fallback_cooldown request_id=%s module=%s from_provider=%s model=%s to_provider=%s reason=%s",
                    _REQUEST_ID_CTX.get(),
                    _MODULE_CTX.get(),
                    provider.name,
                    provider.model_name,
                    next_configured.name,
                    cooldown_reason,
                )
                continue

        try:
            content, model_used = provider.complete(
                messages=messages,
                temperature=effective_temperature,
                max_tokens=effective_max_tokens,
                http_client=http_client,
            )
            if use_cooldown:
                _clear_cooldown(provider.name, provider.model_name)
            if idx > 0:
                logger.info(
                    "llm_event=fallback_success request_id=%s module=%s provider=%s model=%s fallback_reason=%s",
                    _REQUEST_ID_CTX.get(),
                    _MODULE_CTX.get(),
                    provider.name,
                    model_used,
                    fallback_reason or "primary_failed",
                )
            return content, model_used
        except LLMServiceError as exc:
            last_error = exc
            if use_cooldown and exc.error_code in _COOLDOWN_ERROR_CODES:
                _record_cooldown(
                    provider.name,
                    provider.model_name,
                    exc.error_code,
                    settings.LLM_COOLDOWN_SECONDS,
                )
            elif use_cooldown and exc.error_code == "quota_exhausted" and next_configured is not None:
                _record_cooldown(
                    provider.name,
                    provider.model_name,
                    "quota_exhausted",
                    max(settings.LLM_COOLDOWN_SECONDS, 60.0),
                )
            elif use_cooldown and exc.error_code == "rate_limit" and next_configured is not None:
                ra = getattr(exc, "retry_after_seconds", None)
                cooldown_s = min(max(float(ra), 5.0), 60.0) if isinstance(ra, (int, float)) else min(15.0, settings.LLM_COOLDOWN_SECONDS)
                _record_cooldown(
                    provider.name,
                    provider.model_name,
                    "rate_limit",
                    cooldown_s,
                )
            if next_configured is not None and exc.fallback_eligible:
                fallback_reason = f"{exc.error_code or 'error'}:{exc.status_code}"
                logger.warning(
                    "llm_event=fallback_trigger request_id=%s module=%s from_provider=%s model=%s to_provider=%s status=%s reason=%s",
                    _REQUEST_ID_CTX.get(),
                    _MODULE_CTX.get(),
                    provider.name,
                    provider.model_name,
                    next_configured.name,
                    exc.status_code,
                    exc.error_code or "unknown",
                )
                continue
            if next_provider is not None and exc.fallback_eligible and next_configured is None:
                logger.warning(
                    "llm_event=fallback_unconfigured request_id=%s module=%s from_provider=%s to_provider=%s status=%s reason=%s",
                    _REQUEST_ID_CTX.get(),
                    _MODULE_CTX.get(),
                    provider.name,
                    next_provider.name,
                    exc.status_code,
                    exc.error_code or "unknown",
                )
            logger.warning(
                "llm_event=failed request_id=%s module=%s provider=%s status=%s reason=%s",
                _REQUEST_ID_CTX.get(),
                _MODULE_CTX.get(),
                exc.provider or provider.name,
                exc.status_code,
                exc.error_code or "unknown",
            )
            raise

    assert last_error is not None  # pragma: no cover - chain always contains at least 1 provider
    raise last_error


def extract_json_payload(raw_text: str) -> dict | list:
    """Extract and parse a JSON object or array from raw LLM text."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty LLM response.")

    # Remove leading <think>...</think> reasoning block if emitted before structured output
    text = _THINK_BLOCK_RE.sub("", text).strip()

    # Strip wrapping markdown code fences if present
    stripped = _CODE_FENCE_RE.sub("", text).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # Locate the outermost balanced JSON object `{...}` or array `[...]`
    start_obj = stripped.find("{")
    start_arr = stripped.find("[")
    starts = [idx for idx in (start_obj, start_arr) if idx != -1]
    if not starts:
        raise ValueError("No JSON object or array found in LLM output.")

    start_idx = min(starts)
    open_char = stripped[start_idx]
    close_char = "}" if open_char == "{" else "]"
    depth = 0
    in_string = False
    escaped = False

    for pos in range(start_idx, len(stripped)):
        ch = stripped[pos]
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == open_char:
            depth += 1
        elif ch == close_char:
            depth -= 1
            if depth == 0:
                candidate = stripped[start_idx : pos + 1]
                return json.loads(candidate)

    raise ValueError("Unclosed JSON structure in LLM output.")


def generate_structured_json(
    messages: list[dict[str, str]],
    schema_cls: type[TModel],
    settings: Settings,
    http_client: httpx.Client | None = None,
    temperature: float = 0.15,
    max_tokens: int | None = None,
) -> tuple[TModel, str]:
    """Call the centralized LLM service and validate output against a Pydantic model, retrying once on malformed JSON."""
    resolved_max_tokens = max_tokens or settings.PHASE5_LLM_MAX_TOKENS
    raw_text, model_used = generate_chat_completion(
        messages=messages,
        settings=settings,
        http_client=http_client,
        temperature=temperature,
        max_tokens=resolved_max_tokens,
    )

    last_error: Exception | None = None
    for attempt in range(2):
        try:
            parsed = extract_json_payload(raw_text)
            return schema_cls.model_validate(parsed), model_used
        except (ValueError, ValidationError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt == 1:
                break
            is_truncated = isinstance(exc, ValueError) and "Unclosed JSON" in str(exc)
            validation_hint = ""
            if isinstance(exc, ValidationError):
                bad_fields = [
                    f"{'.'.join(str(p) for p in err.get('loc', ()))}: {err.get('msg', 'invalid')}"
                    for err in exc.errors()[:6]
                ]
                validation_hint = f" Schema validation issues: {'; '.join(bad_fields)}."

            if is_truncated:
                retry_max_tokens = min(max(resolved_max_tokens + 1000, 2800), 4096)
                repair_instruction = (
                    "Your previous JSON output was truncated before closing cleanly. "
                    "Return ONLY a single complete, valid JSON object matching the exact schema, "
                    "preserving all distinct findings, metrics, methods, datasets, and limitations "
                    "using crisp 1-sentence phrasing without repetition so the JSON closes completely. "
                    "No markdown fences or extra commentary."
                )
                # Do NOT replay a huge truncated blob on top of an already large prompt (avoids blowing TPM)
                assistant_preview = raw_text[:600] + (" ... [truncated]" if len(raw_text) > 600 else "")
            else:
                retry_max_tokens = max(resolved_max_tokens, 2400)
                repair_instruction = (
                    f"Your previous reply was not valid JSON matching the required schema.{validation_hint} "
                    "Return ONLY a single complete, valid JSON object preserving all substantive details "
                    "and exact source numbers, with no markdown fences or extra text."
                )
                assistant_preview = raw_text[:3000]

            repair_messages = [
                *messages,
                {"role": "assistant", "content": assistant_preview},
                {"role": "user", "content": repair_instruction},
            ]
            raw_text, model_used = generate_chat_completion(
                messages=repair_messages,
                settings=settings,
                http_client=http_client,
                temperature=0.0,
                max_tokens=retry_max_tokens,
            )

    # Log sanitized failure diagnostics (type + field locations / truncation category, NEVER raw prompts or doc text)
    if isinstance(last_error, ValidationError):
        safe_reason = "fields:" + ",".join(
            f"{'.'.join(str(p) for p in err.get('loc', ()))}:{err.get('type', 'invalid')}"
            for err in last_error.errors()[:6]
        )
        user_detail = "The AI model returned a response that did not match the expected structure. Please retry."
    elif isinstance(last_error, ValueError) and "Unclosed JSON" in str(last_error):
        safe_reason = "truncated_unclosed_json"
        user_detail = "The AI model response was cut off before completing the structured report. Please retry or select fewer documents."
    else:
        safe_reason = last_error.__class__.__name__ if last_error else "unknown"
        user_detail = "The AI model returned a malformed structured response. Please retry."

    logger.warning(
        "llm_event=structured_validation_failed request_id=%s module=%s schema=%s model=%s error_type=%s reason=%s",
        _REQUEST_ID_CTX.get(),
        _MODULE_CTX.get(),
        schema_cls.__name__,
        model_used,
        last_error.__class__.__name__ if last_error else "unknown",
        safe_reason,
    )
    raise LLMServiceError(
        user_detail,
        status_code=502,
        error_code="malformed_structured_output",
        retryable=False,
        fallback_eligible=False,
    )
