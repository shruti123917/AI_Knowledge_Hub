"""Tests for multi-provider free-tier fallback (Groq -> Gemini -> OpenRouter -> Ollama) and per-user daily quotas."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi import HTTPException
from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.database.session import dispose_engines, get_db
from app.main import create_app
from app.models.entities import Base
from app.schemas.chat import ChatAskResponse
from app.services import llm_service, quota_service, rag_service
from app.utils.auth import AuthenticatedUser, get_current_user
from app.utils.rate_limit import reset_rate_limits


def _make_settings(**overrides) -> Settings:
    defaults = {
        "_env_file": None,
        "LLM_PROVIDER": "groq",
        "LLM_FALLBACK_PROVIDERS": "gemini,openrouter,ollama",
        "LLM_FALLBACK_PROVIDER": "openrouter",
        "GROQ_API_KEY": "gsk-test-secret-123456",
        "GROQ_MODEL": "llama-3.3-70b-versatile",
        "GEMINI_API_KEY": "AIza-test-gemini-secret-123456",
        "GEMINI_MODEL": "gemini-2.5-flash",
        "OPENROUTER_API_KEY": "sk-or-test-secret-789012",
        "OPENROUTER_MODEL": "meta-llama/llama-3.1-8b-instruct",
        "OLLAMA_BASE_URL": "http://127.0.0.1:11434/v1",
        "OLLAMA_MODEL": "qwen2.5:3b",
        "LLM_TIMEOUT": 30.0,
        "LLM_MAX_RETRIES": 0,
        "LLM_COOLDOWN_SECONDS": 60.0,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _ok_response(content: str, model: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": model,
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        },
    )


def test_multi_provider_settings_chain_and_validation() -> None:
    s = _make_settings(LLM_FALLBACK_PROVIDERS=" Gemini , OPENROUTER, gemini, ollama , groq ")
    assert s.active_llm_provider == "groq"
    assert s.active_llm_fallback_providers == ["gemini", "openrouter", "ollama"]
    assert s.active_llm_fallback_provider == "gemini"
    assert s.active_llm_provider_chain == ["groq", "gemini", "openrouter", "ollama"]
    assert [p.name for p in llm_service.build_provider_chain(s)] == [
        "groq",
        "gemini",
        "openrouter",
        "ollama",
    ]

    # Legacy single fallback still respected when LLM_FALLBACK_PROVIDERS is blank
    legacy = _make_settings(LLM_FALLBACK_PROVIDERS="", LLM_FALLBACK_PROVIDER="gemini")
    assert legacy.active_llm_fallback_providers == ["gemini"]

    # Explicit 'none' disables all fallbacks even if legacy LLM_FALLBACK_PROVIDER is set
    disabled = _make_settings(LLM_FALLBACK_PROVIDERS="none", LLM_FALLBACK_PROVIDER="openrouter")
    assert disabled.active_llm_fallback_providers == []
    assert disabled.active_llm_fallback_provider is None

    # Invalid provider rejected
    with pytest.raises(ValueError):
        _make_settings(LLM_FALLBACK_PROVIDERS="gemini,not_a_provider")

    # Ollama unconfigured when OLLAMA_MODEL is empty
    no_ollama = _make_settings(OLLAMA_MODEL="")
    assert no_ollama.is_ollama_configured is False


def test_full_fallback_chain_groq_gemini_openrouter_ollama() -> None:
    llm_service.reset_provider_cooldowns()
    hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.host == "api.groq.com":
            return httpx.Response(429, json={"error": {"message": "tokens per day (TPD) exceeded"}})
        if request.url.host == "generativelanguage.googleapis.com":
            return httpx.Response(429, json={"error": {"message": "Quota exceeded for daily requests"}})
        if request.url.host == "openrouter.ai":
            return httpx.Response(429, json={"error": {"message": "free-models-per-day exceeded"}})
        body = json.loads(request.content.decode("utf-8"))
        assert "authorization" not in {k.lower() for k in request.headers}
        assert body["model"] == "qwen2.5:3b"
        assert body["options"]["num_ctx"] == 8192
        return _ok_response("Served by local Ollama", model="qwen2.5:3b")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        text, model_used = llm_service.generate_chat_completion(
            [{"role": "user", "content": "Hello"}],
            _make_settings(),
            http_client=client,
        )

    assert text == "Served by local Ollama"
    assert model_used == "qwen2.5:3b"
    assert hosts == [
        "api.groq.com",
        "generativelanguage.googleapis.com",
        "openrouter.ai",
        "127.0.0.1",
    ]


def test_unconfigured_middle_provider_is_skipped_cleanly() -> None:
    llm_service.reset_provider_cooldowns()
    hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.host == "api.groq.com":
            return httpx.Response(503, json={"error": {"message": "Overloaded"}})
        return _ok_response("Served by OpenRouter", model="meta-llama/llama-3.1-8b-instruct")

    settings = _make_settings(GEMINI_API_KEY="", OLLAMA_MODEL="")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        text, model_used = llm_service.generate_chat_completion(
            [{"role": "user", "content": "Test"}],
            settings,
            http_client=client,
        )

    assert text == "Served by OpenRouter"
    assert model_used == "meta-llama/llama-3.1-8b-instruct"
    assert hosts == ["api.groq.com", "openrouter.ai"]


def test_gemini_parameter_isolation_and_secret_redaction(caplog) -> None:
    gemini_secret = "AIza-super-secret-gemini-key-999"
    seen: list[tuple[str, dict[str, str], dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), dict(request.headers), json.loads(request.content.decode("utf-8"))))
        if request.url.host == "api.groq.com":
            return httpx.Response(503, json={"error": {"message": "down"}})
        return _ok_response("Hello from Gemini", model="gemini-2.5-flash")

    settings = _make_settings(GEMINI_API_KEY=gemini_secret, LLM_FALLBACK_PROVIDERS="gemini")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        text, model_used = llm_service.generate_chat_completion(
            [{"role": "user", "content": "Hi"}],
            settings,
            http_client=client,
            temperature=0.2,
            max_tokens=256,
        )

    assert text == "Hello from Gemini"
    assert model_used == "gemini-2.5-flash"
    url, headers, body = seen[1]
    assert url == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    assert headers.get("authorization") == f"Bearer {gemini_secret}"
    assert "reasoning" not in body
    assert "http-referer" not in {k.lower() for k in headers}

    # Verify Gemini API key is redacted from errors and logs
    def leak_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"error": {"message": f"Invalid key {gemini_secret}"}})

    with caplog.at_level(logging.DEBUG):
        with httpx.Client(transport=httpx.MockTransport(leak_handler)) as client:
            with pytest.raises(llm_service.LLMServiceError) as exc_info:
                llm_service.generate_chat_completion(
                    [{"role": "user", "content": "Hi"}],
                    _make_settings(LLM_PROVIDER="gemini", LLM_FALLBACK_PROVIDERS="none", GEMINI_API_KEY=gemini_secret),
                    http_client=client,
                )
    assert gemini_secret not in str(exc_info.value)
    assert gemini_secret not in caplog.text
    assert "[REDACTED]" in str(exc_info.value)


def test_ollama_connect_error_fails_fast_with_zero_retries() -> None:
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        raise httpx.ConnectError("Connection refused", request=request)

    settings = _make_settings(LLM_PROVIDER="ollama", LLM_FALLBACK_PROVIDERS="none", LLM_MAX_RETRIES=3)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(llm_service.LLMServiceError) as exc_info:
            llm_service.generate_chat_completion(
                [{"role": "user", "content": "Hi"}],
                settings,
                http_client=client,
            )

    assert exc_info.value.status_code == 503
    assert exc_info.value.error_code == "service_unavailable"
    assert attempts["count"] == 1  # No wasted retries when Ollama is stopped


def test_system_status_reports_multi_provider_chain_without_secrets() -> None:
    settings = _make_settings(
        GEMINI_API_KEY="AIza-never-leak-this",
        GROQ_API_KEY="gsk-never-leak-this",
        OPENROUTER_API_KEY="sk-or-never-leak-this",
    )
    app = create_app(settings)
    client = TestClient(app)

    resp = client.get("/api/v1/system/status")
    assert resp.status_code == 200
    integrations = resp.json()["integrations"]
    assert integrations["llm_provider_chain"] == ["groq", "gemini", "openrouter", "ollama"]
    assert integrations["llm_fallback_providers"] == ["gemini", "openrouter", "ollama"]
    assert integrations["gemini_configured"] is True
    assert integrations["ollama_configured"] is True
    assert integrations["user_quota_enabled"] is True
    assert "AIza-never-leak-this" not in resp.text
    assert "gsk-never-leak-this" not in resp.text
    assert "sk-or-never-leak-this" not in resp.text


def test_per_user_daily_quota_isolates_users_and_resets_next_day(tmp_path: Path) -> None:
    quota_service.reset_quota_state()
    db_path = tmp_path / "quota_test.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)

    user_a = AuthenticatedUser(id=uuid4(), email="user_a@example.com")
    user_b = AuthenticatedUser(id=uuid4(), email="user_b@example.com")
    settings = _make_settings(USER_DAILY_AGENT_LIMIT=2, USER_DAILY_CHAT_LIMIT=3)

    day_1 = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
    day_2 = datetime(2026, 12, 31, 0, 5, tzinfo=timezone.utc)

    with SessionLocal() as db:
        # User A consumes all 2 daily agent runs
        assert quota_service.consume_user_quota(db, user_a, "agent", settings, now=day_1) == 1
        assert quota_service.consume_user_quota(db, user_a, "agent", settings, now=day_1) == 2
        with pytest.raises(HTTPException) as exc_info:
            quota_service.consume_user_quota(db, user_a, "agent", settings, now=day_1)
        assert exc_info.value.status_code == 429
        assert "Retry-After" in exc_info.value.headers

        # User B is completely unaffected
        assert quota_service.consume_user_quota(db, user_b, "agent", settings, now=day_1) == 1

        # Next UTC day resets User A's quota automatically
        assert quota_service.consume_user_quota(db, user_a, "agent", settings, now=day_2) == 1

        # Refund returns 1 unit on server/LLM failure
        quota_service.refund_user_quota(db, user_a, "agent", settings, now=day_2)
        status_after = quota_service.get_user_quota_status(db, user_a, settings, now=day_2)
        agent_item = next(f for f in status_after.features if f.feature == "agent")
        assert agent_item.used == 0
        assert agent_item.remaining == 2

    engine.dispose()
    dispose_engines()


def test_quota_missing_table_falls_back_in_memory_without_500(tmp_path: Path) -> None:
    quota_service.reset_quota_state()
    db_path = tmp_path / "no_quota_table.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    SessionLocal = sessionmaker(bind=engine)

    user = AuthenticatedUser(id=uuid4(), email="fallback@example.com")
    settings = _make_settings(USER_DAILY_CHAT_LIMIT=1)

    with SessionLocal() as db:
        assert quota_service.consume_user_quota(db, user, "chat", settings) == 1
        with pytest.raises(HTTPException) as exc_info:
            quota_service.consume_user_quota(db, user, "chat", settings)
        assert exc_info.value.status_code == 429

    quota_service.reset_quota_state()
    engine.dispose()
    dispose_engines()


def test_concurrent_agent_slot_limit_per_user() -> None:
    quota_service.reset_quota_state()
    user_a = uuid4()
    user_b = uuid4()
    settings = _make_settings(USER_MAX_CONCURRENT_AGENT_RUNS=1)

    with quota_service.agent_execution_slot(user_a, settings):
        assert quota_service.get_active_agent_runs(user_a) == 1
        with pytest.raises(HTTPException) as exc_info:
            quota_service.acquire_agent_slot(user_a, settings)
        assert exc_info.value.status_code == 429

        # Different user can run concurrently
        with quota_service.agent_execution_slot(user_b, settings):
            assert quota_service.get_active_agent_runs(user_b) == 1

    assert quota_service.get_active_agent_runs(user_a) == 0


def test_chat_endpoint_enforces_quota_and_refunds_on_llm_error(tmp_path: Path, monkeypatch) -> None:
    reset_rate_limits()
    quota_service.reset_quota_state()
    db_path = tmp_path / "chat_quota_api.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)

    user = AuthenticatedUser(id=uuid4(), email="tester@example.com")
    settings = _make_settings(USER_DAILY_CHAT_LIMIT=1)
    app = create_app(settings)

    def _override_db():
        with SessionLocal() as db:
            yield db

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_current_user] = lambda: user

    call_mode = {"fail": True}

    def _fake_ask_question(**kwargs):
        if call_mode["fail"]:
            raise llm_service.LLMServiceError("All providers down", status_code=503)
        return ChatAskResponse(
            session_id=uuid4(),
            session_title="Test Session",
            user_message_id=uuid4(),
            assistant_message_id=uuid4(),
            answer="Grounded answer",
            citations=[],
            model_used="gemini-2.5-flash",
            retrieved_count=0,
        )

    monkeypatch.setattr(rag_service, "ask_question", _fake_ask_question)
    client = TestClient(app)

    # First call fails with LLMServiceError -> quota is refunded
    r1 = client.post("/api/v1/chat/ask", json={"question": "Hello"})
    assert r1.status_code == 503

    # Quota status endpoint shows 0 used / 1 remaining
    q1 = client.get("/api/v1/system/quota")
    assert q1.status_code == 200
    chat_q1 = next(f for f in q1.json()["features"] if f["feature"] == "chat")
    assert chat_q1["used"] == 0
    assert chat_q1["remaining"] == 1

    # Second call succeeds -> consumes the 1 allowed unit
    call_mode["fail"] = False
    r2 = client.post("/api/v1/chat/ask", json={"question": "Hello again"})
    assert r2.status_code == 200

    # Third call hits per-user daily quota (HTTP 429)
    r3 = client.post("/api/v1/chat/ask", json={"question": "One too many"})
    assert r3.status_code == 429
    assert "Daily RAG Chat limit reached" in r3.json()["detail"]

    reset_rate_limits()
    quota_service.reset_quota_state()
    engine.dispose()
    dispose_engines()
