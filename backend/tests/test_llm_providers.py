"""Mocked unit tests for centralized LLM provider routing (Groq primary + OpenRouter fallback)."""

import json
import logging
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
import httpx
from pydantic import BaseModel
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.database.session import dispose_engines
from app.main import create_app
from app.models.entities import Base, Document, DocumentChunk
from app.schemas.chat import ChatAskRequest
from app.services import embedding_service, llm_service, rag_service, summarization_service
from app.utils.auth import AuthenticatedUser


def _make_settings(**overrides) -> Settings:
    defaults = {
        "_env_file": None,
        "LLM_PROVIDER": "groq",
        "LLM_FALLBACK_PROVIDER": "openrouter",
        "GROQ_API_KEY": "gsk-test-secret-key-123456",
        "GROQ_MODEL": "llama-3.3-70b-versatile",
        "OPENROUTER_API_KEY": "sk-or-test-secret-key-789012",
        "OPENROUTER_MODEL": "meta-llama/llama-3.1-8b-instruct",
        "LLM_TIMEOUT": 30.0,
        "LLM_MAX_RETRIES": 2,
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


def test_settings_validation_and_provider_chain_deduplication() -> None:
    s = _make_settings(LLM_PROVIDER="GROQ", LLM_FALLBACK_PROVIDER="OpenRouter")
    assert s.active_llm_provider == "groq"
    assert s.active_llm_fallback_provider == "openrouter"
    assert [p.name for p in llm_service.build_provider_chain(s)] == ["groq", "openrouter"]

    # Same provider configured as fallback deduplicates to single entry (no loops)
    same = _make_settings(LLM_PROVIDER="groq", LLM_FALLBACK_PROVIDER="groq")
    assert same.active_llm_fallback_provider is None
    assert [p.name for p in llm_service.build_provider_chain(same)] == ["groq"]

    # Disabled fallback
    none_fb = _make_settings(LLM_FALLBACK_PROVIDER="none")
    assert none_fb.active_llm_fallback_provider is None
    assert [p.name for p in llm_service.build_provider_chain(none_fb)] == ["groq"]

    # Invalid provider rejected
    with pytest.raises(ValueError):
        _make_settings(LLM_PROVIDER="unknown_provider")
    with pytest.raises(ValueError):
        _make_settings(LLM_FALLBACK_PROVIDER="unknown_provider")

    # Groq requires an explicitly configured model (no invented default)
    missing_model = _make_settings(GROQ_MODEL="")
    assert missing_model.is_groq_configured is False
    assert missing_model.is_llm_configured is True  # OpenRouter fallback still configured


def test_groq_primary_success_and_provider_parameter_isolation() -> None:
    seen: list[tuple[str, dict[str, str], dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen.append((str(request.url), dict(request.headers), body))
        return _ok_response("Hello from Groq", model="qwen/qwen3-32b")

    # Even for reasoning-like model names, Groq MUST NOT receive OpenRouter's `reasoning` field or headers
    settings = _make_settings(GROQ_MODEL="qwen/qwen3-32b-thinking")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        text, model_used = llm_service.generate_chat_completion(
            [{"role": "user", "content": "Hi"}],
            settings,
            http_client=client,
            temperature=0.1,
            max_tokens=512,
        )

    assert text == "Hello from Groq"
    assert model_used == "qwen/qwen3-32b"
    assert len(seen) == 1
    url, headers, body = seen[0]
    assert url == "https://api.groq.com/openai/v1/chat/completions"
    assert headers.get("authorization") == f"Bearer {settings.GROQ_API_KEY}"
    assert "http-referer" not in {k.lower() for k in headers}
    assert "x-title" not in {k.lower() for k in headers}
    assert "reasoning" not in body
    assert body["model"] == "qwen/qwen3-32b-thinking"
    assert body["max_tokens"] == 512
    assert body["temperature"] == 0.1


def test_groq_missing_key_or_model_triggers_fallback_or_503() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return _ok_response("Fallback answer", model="meta-llama/llama-3.1-8b-instruct")

    # Missing GROQ_API_KEY with no fallback -> 503
    with pytest.raises(llm_service.LLMServiceError) as exc_info:
        llm_service.generate_chat_completion(
            [{"role": "user", "content": "Hi"}],
            _make_settings(GROQ_API_KEY="", LLM_FALLBACK_PROVIDER=""),
        )
    assert exc_info.value.status_code == 503

    # Missing GROQ_MODEL with no fallback -> 503
    with pytest.raises(llm_service.LLMServiceError) as model_exc:
        llm_service.generate_chat_completion(
            [{"role": "user", "content": "Hi"}],
            _make_settings(GROQ_MODEL="", LLM_FALLBACK_PROVIDER=""),
        )
    assert model_exc.value.status_code == 503
    assert "GROQ_MODEL" in str(model_exc.value)

    # Missing GROQ_MODEL with OpenRouter fallback -> succeeds on OpenRouter
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        text, model_used = llm_service.generate_chat_completion(
            [{"role": "user", "content": "Hi"}],
            _make_settings(GROQ_MODEL=""),
            http_client=client,
        )
    assert text == "Fallback answer"
    assert model_used == "meta-llama/llama-3.1-8b-instruct"
    assert calls == ["openrouter.ai"]


@pytest.mark.parametrize(
    "status_code,payload",
    [
        (401, {"error": {"message": "Invalid API Key"}}),
        (403, {"error": {"message": "Forbidden"}}),
        (404, {"error": {"message": "Model not found"}}),
        (400, {"error": {"code": "model_decommissioned", "message": "The model has been decommissioned"}}),
        (429, {"error": {"message": "Rate limit reached: tokens per day (TPD) exceeded"}}),
    ],
)
def test_non_retryable_groq_failures_immediately_fallback_without_duplicate_retries(
    status_code: int,
    payload: dict,
) -> None:
    hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.host == "api.groq.com":
            return httpx.Response(status_code, json=payload)
        return _ok_response("Served by OpenRouter", model="meta-llama/llama-3.1-8b-instruct")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        text, model_used = llm_service.generate_chat_completion(
            [{"role": "user", "content": "Test"}],
            _make_settings(LLM_MAX_RETRIES=2),
            http_client=client,
        )

    assert text == "Served by OpenRouter"
    assert model_used == "meta-llama/llama-3.1-8b-instruct"
    # Exactly 1 attempt on Groq (no wasted retries) + 1 attempt on OpenRouter
    assert hosts == ["api.groq.com", "openrouter.ai"]


def test_groq_burst_rate_limit_retries_with_bounded_backoff_then_fallback() -> None:
    hosts: list[str] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.host == "api.groq.com":
            return httpx.Response(
                429,
                headers={"retry-after": "1.5"},
                json={"error": {"message": "Rate limit reached for requests per minute"}},
            )
        return _ok_response("Recovered via OpenRouter", model="meta-llama/llama-3.1-8b-instruct")

    with patch("app.services.llm_service.time.sleep", side_effect=sleeps.append):
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            text, model_used = llm_service.generate_chat_completion(
                [{"role": "user", "content": "Test"}],
                _make_settings(LLM_MAX_RETRIES=2),
                http_client=client,
            )

    assert text == "Recovered via OpenRouter"
    assert model_used == "meta-llama/llama-3.1-8b-instruct"
    assert hosts == ["api.groq.com", "api.groq.com", "api.groq.com", "openrouter.ai"]
    assert sleeps == [1.5, 1.5]


def test_groq_timeout_retries_then_falls_back_to_openrouter() -> None:
    hosts: list[str] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.host == "api.groq.com":
            raise httpx.ReadTimeout("timed out", request=request)
        return _ok_response("OpenRouter timeout fallback", model="meta-llama/llama-3.1-8b-instruct")

    with patch("app.services.llm_service.time.sleep", side_effect=sleeps.append):
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            text, model_used = llm_service.generate_chat_completion(
                [{"role": "user", "content": "Test"}],
                _make_settings(LLM_MAX_RETRIES=1),
                http_client=client,
            )

    assert text == "OpenRouter timeout fallback"
    assert model_used == "meta-llama/llama-3.1-8b-instruct"
    assert hosts == ["api.groq.com", "api.groq.com", "openrouter.ai"]
    assert len(sleeps) == 1
    assert 0.25 <= sleeps[0] <= 4.0


def test_non_model_bad_request_does_not_duplicate_on_fallback() -> None:
    hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        return httpx.Response(
            400,
            json={"error": {"code": "invalid_request_error", "message": "Invalid messages payload"}},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(llm_service.LLMServiceError) as exc_info:
            llm_service.generate_chat_completion(
                [{"role": "user", "content": "Test"}],
                _make_settings(),
                http_client=client,
            )

    assert exc_info.value.status_code == 502
    assert hosts == ["api.groq.com"]  # No duplicate request sent to OpenRouter


def test_malformed_provider_envelope_triggers_fallback() -> None:
    hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.host == "api.groq.com":
            return httpx.Response(200, json={"unexpected": "shape"})
        return _ok_response("Valid fallback response", model="meta-llama/llama-3.1-8b-instruct")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        text, model_used = llm_service.generate_chat_completion(
            [{"role": "user", "content": "Test"}],
            _make_settings(),
            http_client=client,
        )

    assert text == "Valid fallback response"
    assert model_used == "meta-llama/llama-3.1-8b-instruct"
    assert hosts == ["api.groq.com", "openrouter.ai"]


def test_groq_empty_content_retry_omits_openrouter_reasoning_param() -> None:
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content.decode("utf-8")))
        if len(bodies) == 1:
            return httpx.Response(
                200,
                json={
                    "model": "llama-3.3-70b-versatile",
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {"role": "assistant", "content": ""},
                        }
                    ],
                },
            )
        return _ok_response("Retried answer", model="llama-3.3-70b-versatile")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        text, model_used = llm_service.generate_chat_completion(
            [{"role": "user", "content": "Test"}],
            _make_settings(),
            http_client=client,
            max_tokens=512,
        )

    assert text == "Retried answer"
    assert model_used == "llama-3.3-70b-versatile"
    assert len(bodies) == 2
    assert "reasoning" not in bodies[0]
    assert "reasoning" not in bodies[1]
    assert bodies[1]["max_tokens"] >= 2048


def test_openrouter_reasoning_payload_and_402_budget_retry() -> None:
    calls: list[tuple[dict[str, str], dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((dict(request.headers), json.loads(request.content.decode("utf-8"))))
        if len(calls) == 1:
            return httpx.Response(402, json={"error": {"message": "Insufficient credits"}})
        return _ok_response("Budget reduced ok", model="nvidia/nemotron-3.5-lightning:free")

    settings = _make_settings(
        LLM_PROVIDER="openrouter",
        LLM_FALLBACK_PROVIDER="",
        OPENROUTER_MODEL="nvidia/nemotron-3.5-lightning:free",
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        text, model_used = llm_service.generate_chat_completion(
            [{"role": "user", "content": "Test"}],
            settings,
            http_client=client,
            max_tokens=2000,
        )

    assert text == "Budget reduced ok"
    assert model_used == "nvidia/nemotron-3.5-lightning:free"
    assert len(calls) == 2
    headers, first_body = calls[0]
    _, second_body = calls[1]
    assert headers.get("http-referer") == settings.OPENROUTER_APP_URL
    assert headers.get("x-title") == settings.OPENROUTER_APP_TITLE
    assert first_body["reasoning"] == {"enabled": False}
    assert second_body["max_tokens"] < first_body["max_tokens"]


def test_api_keys_are_redacted_from_errors_and_logs(caplog) -> None:
    groq_secret = "gsk-super-secret-value-999999"
    openrouter_secret = "sk-or-super-secret-value-888888"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"error": {"message": f"Bad key {groq_secret} and Bearer {openrouter_secret}"}},
        )

    settings = _make_settings(
        GROQ_API_KEY=groq_secret,
        OPENROUTER_API_KEY=openrouter_secret,
        LLM_MAX_RETRIES=0,
    )
    with caplog.at_level(logging.DEBUG):
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(llm_service.LLMServiceError) as exc_info:
                llm_service.generate_chat_completion(
                    [{"role": "user", "content": "Test"}],
                    settings,
                    http_client=client,
                )

    combined = f"{exc_info.value} {caplog.text}"
    assert groq_secret not in combined
    assert openrouter_secret not in combined
    assert "[REDACTED]" in str(exc_info.value)


def test_structured_json_strips_think_block_and_repairs_once() -> None:
    class _Item(BaseModel):
        topic: str
        score: int

    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return _ok_response("<think>internal notes</think> invalid {json", model="llama-3.3-70b-versatile")
        return _ok_response(
            '<think>fixing output</think>\n```json\n{"topic": "RAG", "score": 9}\n```',
            model="llama-3.3-70b-versatile",
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        parsed, model_used = llm_service.generate_structured_json(
            [{"role": "user", "content": "Return JSON"}],
            _Item,
            _make_settings(),
            http_client=client,
        )

    assert parsed.topic == "RAG"
    assert parsed.score == 9
    assert model_used == "llama-3.3-70b-versatile"
    assert attempts["count"] == 2


def test_system_status_reports_provider_metadata_without_secrets() -> None:
    settings = _make_settings(
        GROQ_API_KEY="gsk-never-leak-this",
        OPENROUTER_API_KEY="sk-or-never-leak-this",
    )
    app = create_app(settings)
    client = TestClient(app)

    response = client.get("/api/v1/system/status")
    assert response.status_code == 200
    integrations = response.json()["integrations"]

    assert integrations["llm_provider"] == "groq"
    assert integrations["llm_fallback_provider"] == "openrouter"
    assert integrations["llm_configured"] is True
    assert integrations["llm_model"] == "llama-3.3-70b-versatile"
    assert integrations["groq_configured"] is True
    assert integrations["groq_model"] == "llama-3.3-70b-versatile"
    assert integrations["openrouter_configured"] is True
    assert "gsk-never-leak-this" not in response.text
    assert "sk-or-never-leak-this" not in response.text


def test_rag_and_summarization_preserve_citations_on_fallback(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "llm_fallback_e2e.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)

    user = AuthenticatedUser(id=uuid4(), email="researcher@example.com", role="authenticated")
    with SessionLocal() as db:
        doc = Document(
            user_id=user.id,
            title="Groq Routing Study",
            original_filename="routing_study.pdf",
            file_type="pdf",
            processing_status="completed",
            total_pages=2,
        )
        db.add(doc)
        db.flush()
        db.add(
            DocumentChunk(
                document_id=doc.id,
                user_id=user.id,
                chunk_index=0,
                page_number=1,
                content="Centralized routing enables reliable fallback while preserving citations.",
                embedding=[1.0] + [0.0] * 383,
            )
        )
        db.commit()
        doc_id = doc.id

    class _DummyEncoder:
        def encode(self, texts, **kwargs):
            return [[1.0] + [0.0] * 383 for _ in texts]

    monkeypatch.setattr(embedding_service, "get_embedding_model", lambda settings: _DummyEncoder())

    def fallback_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.groq.com":
            return httpx.Response(503, json={"error": {"message": "Service temporarily unavailable"}})
        body = json.loads(request.content.decode("utf-8"))
        prompt = body["messages"][-1]["content"]
        if "Return ONLY valid JSON" in prompt:
            return _ok_response(
                json.dumps(
                    {
                        "overview": "Centralized routing preserves citations during failover.",
                        "main_topics": ["Routing"],
                        "section_summaries": [
                            {
                                "section_title": "Overview",
                                "summary": "Fallback keeps citations intact.",
                                "source_numbers": [1],
                            }
                        ],
                        "important_points": ["Failover works"],
                        "key_terminology": [],
                        "important_findings": ["Reliable fallback"],
                        "key_takeaways": ["Keep citations"],
                        "conclusions": ["Works"],
                        "cited_sources": [1],
                    }
                ),
                model="meta-llama/llama-3.1-8b-instruct",
            )
        return _ok_response(
            "Centralized routing enables reliable fallback [Source 1].",
            model="meta-llama/llama-3.1-8b-instruct",
        )

    settings = _make_settings(LLM_MAX_RETRIES=0, RETRIEVAL_MIN_SEMANTIC_SCORE=0.0)
    with SessionLocal() as db:
        with httpx.Client(transport=httpx.MockTransport(fallback_handler)) as client:
            rag_resp = rag_service.ask_question(
                db=db,
                user=user,
                payload=ChatAskRequest(question="What does centralized routing enable?", scope_type="document", scope_id=doc_id),
                settings=settings,
                http_client=client,
            )
            assert rag_resp.model_used == "meta-llama/llama-3.1-8b-instruct"
            assert len(rag_resp.citations) == 1
            assert rag_resp.citations[0].document_id == doc_id
            assert rag_resp.citations[0].filename == "routing_study.pdf"

            summary_resp = summarization_service.summarize_documents(
                db=db,
                user=user,
                document_ids=[doc_id],
                summary_type="short",
                settings=settings,
                http_client=client,
            )
            assert summary_resp.model_used == "meta-llama/llama-3.1-8b-instruct"
            assert len(summary_resp.citations) == 1
            assert summary_resp.citations[0].document_id == doc_id
            assert summary_resp.citations[0].page_number == 1

    engine.dispose()
    dispose_engines()
