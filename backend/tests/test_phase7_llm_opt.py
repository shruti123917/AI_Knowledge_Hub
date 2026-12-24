"""Phase 7 tests for HTTP connection pooling, cooldown circuit-breaker, jitter, telemetry, and health checks."""

import json
import logging
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx
import pytest

from app.config import Settings
from app.main import create_app
from app.services import embedding_service, llm_service


def _settings(**overrides) -> Settings:
    defaults = {
        "_env_file": None,
        "LLM_PROVIDER": "groq",
        "LLM_FALLBACK_PROVIDER": "openrouter",
        "GROQ_API_KEY": "gsk-secret-never-log-1234",
        "GROQ_MODEL": "qwen/qwen3.8-27b",
        "OPENROUTER_API_KEY": "sk-or-secret-never-log-5678",
        "OPENROUTER_MODEL": "nvidia/nemotron-3.5-lightning:free",
        "LLM_TIMEOUT": 30.0,
        "LLM_MAX_RETRIES": 2,
        "LLM_COOLDOWN_SECONDS": 60.0,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_http_client_pooling_and_cleanup() -> None:
    llm_service.close_http_clients()
    c1 = llm_service._get_pooled_http_client("https://api.groq.com/openai/v1", 30.0)
    c2 = llm_service._get_pooled_http_client("https://api.groq.com/openai/v1/", 30.0)
    c3 = llm_service._get_pooled_http_client("https://openrouter.ai/api/v1", 30.0)

    assert c1 is c2
    assert c1 is not c3
    assert not c1.is_closed

    llm_service.close_http_clients()
    assert c1.is_closed
    assert c3.is_closed


def test_retry_backoff_uses_bounded_jitter_and_respects_retry_after() -> None:
    # No Retry-After header -> exponential base * jitter within [0.8, 1.2]
    delays = [llm_service._compute_retry_delay(None, attempt=0) for _ in range(25)]
    assert all(0.39 <= d <= 0.61 for d in delays)
    assert len({round(d, 4) for d in delays}) > 1  # jitter varies

    # Exact Retry-After honored & clamped
    resp_ok = httpx.Response(429, headers={"retry-after": "1.75"})
    assert llm_service._compute_retry_delay(resp_ok, attempt=0) == 1.75

    resp_huge = httpx.Response(429, headers={"retry-after": "999"})
    assert llm_service._compute_retry_delay(resp_huge, attempt=0) == 4.0


def test_permanent_primary_failure_triggers_cooldown_circuit_breaker() -> None:
    llm_service.reset_provider_cooldowns()
    calls: list[str] = []

    def mock_post(self, url, headers=None, json=None):
        calls.append(url)
        if "api.groq.com" in url:
            return httpx.Response(
                404,
                json={"error": {"code": "model_not_found", "message": "Model not found"}},
            )
        return httpx.Response(
            200,
            json={
                "model": "nvidia/nemotron-3.5-lightning:free",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
        )

    settings = _settings(LLM_COOLDOWN_SECONDS=60.0)
    with patch.object(httpx.Client, "post", mock_post):
        # First request hits Groq (404 -> records cooldown) then OpenRouter (200)
        text1, model1 = llm_service.generate_chat_completion([{"role": "user", "content": "Hi"}], settings)
        assert text1 == "OK"
        assert model1 == "nvidia/nemotron-3.5-lightning:free"
        assert llm_service.get_provider_cooldown_reason("groq", "qwen/qwen3.8-27b") == "model_unavailable"

        # Second request SKIPS Groq completely and goes straight to OpenRouter!
        text2, model2 = llm_service.generate_chat_completion([{"role": "user", "content": "Hi again"}], settings)
        assert text2 == "OK"
        assert model2 == "nvidia/nemotron-3.5-lightning:free"

    assert sum("api.groq.com" in u for u in calls) == 1
    assert sum("openrouter.ai" in u for u in calls) == 2

    llm_service.reset_provider_cooldowns()
    llm_service.close_http_clients()


def test_both_providers_unavailable_raises_sanitized_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={"error": {"message": "Down with key gsk-secret-never-log-1234"}},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(llm_service.LLMServiceError) as exc_info:
            llm_service.generate_chat_completion(
                [{"role": "user", "content": "Test"}],
                _settings(LLM_MAX_RETRIES=0),
                http_client=client,
            )

    assert exc_info.value.status_code == 502
    assert "gsk-secret-never-log-1234" not in str(exc_info.value)
    assert "sk-or-secret-never-log-5678" not in str(exc_info.value)


def test_structured_telemetry_logs_usage_without_secrets_or_prompts(caplog) -> None:
    secret_prompt = "PRIVATE_USER_DOCUMENT_CONTENT_XYZ"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "qwen/qwen3.8-27b",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Done"}}],
                "usage": {"prompt_tokens": 42, "completion_tokens": 8, "total_tokens": 50},
            },
        )

    tokens = llm_service.set_request_context(request_id="req-abc123", module="summarizer")
    try:
        with caplog.at_level(logging.INFO, logger="app.services.llm_service"):
            with httpx.Client(transport=httpx.MockTransport(handler)) as client:
                text, model = llm_service.generate_chat_completion(
                    [{"role": "user", "content": secret_prompt}],
                    _settings(),
                    http_client=client,
                )
    finally:
        llm_service.reset_request_context(tokens)

    assert text == "Done"
    assert model == "qwen/qwen3.8-27b"
    assert "llm_event=completion" in caplog.text
    assert "request_id=req-abc123" in caplog.text
    assert "module=summarizer" in caplog.text
    assert "total_tokens=50" in caplog.text
    assert secret_prompt not in caplog.text
    assert "gsk-secret-never-log-1234" not in caplog.text


def test_health_status_and_request_id_header_without_lazy_embedding_load() -> None:
    llm_service.reset_provider_cooldowns()
    settings = _settings(DATABASE_URL="")
    app = create_app(settings)
    client = TestClient(app)

    resp = client.get("/api/v1/system/status", headers={"X-Request-ID": "trace-42"})
    assert resp.status_code == 200
    assert resp.headers.get("x-request-id") == "trace-42"

    integrations = resp.json()["integrations"]
    assert integrations["llm_primary_status"] == "configured"
    assert integrations["llm_fallback_status"] == "configured"
    assert integrations["llm_cooldown_active"] is False
    assert isinstance(integrations["embedding_model_loaded"], bool)
    assert integrations["database_connected"] is False
    assert "gsk-secret-never-log-1234" not in resp.text
    assert "sk-or-secret-never-log-5678" not in resp.text
