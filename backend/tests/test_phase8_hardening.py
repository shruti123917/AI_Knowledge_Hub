"""Phase 8 hardening tests: Groq multi-model rotation, short-summary sampling, SSE cancel, 2-doc compare, rate limits."""

import json
from pathlib import Path
import threading
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.database.session import dispose_engines
from app.main import create_app
from app.models.entities import Base, Document, DocumentChunk
from app.schemas.agent import AgentResearchRequest
from app.services import (
    agent_service,
    comparison_service,
    document_context_service,
    embedding_service,
    llm_service,
    summarization_service,
)
from app.services.retrieval_service import RetrievedChunk
from app.utils.auth import AuthenticatedUser, get_current_user
from app.utils.rate_limit import check_rate_limit, reset_rate_limits


def _phase8_settings(**overrides) -> Settings:
    defaults = {
        "_env_file": None,
        "LLM_PROVIDER": "groq",
        "LLM_FALLBACK_PROVIDER": "openrouter",
        "GROQ_API_KEY": "gsk-phase8-test-secret",
        "GROQ_MODEL": "qwen/qwen3.8-27b",
        "GROQ_FALLBACK_MODEL": "openai/gpt-oss-120b",
        "OPENROUTER_API_KEY": "sk-or-phase8-test-secret",
        "OPENROUTER_MODEL": "nvidia/nemotron-3.5-lightning:free",
        "LLM_MAX_RETRIES": 0,
        "LLM_COOLDOWN_SECONDS": 60.0,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_groq_multi_model_rotation_and_rate_limit_snapshots() -> None:
    llm_service.reset_provider_cooldowns()
    settings = _phase8_settings()
    chain = llm_service.build_provider_chain(settings)
    assert [(p.name, p.model_name) for p in chain] == [
        ("groq", "qwen/qwen3.8-27b"),
        ("groq", "openai/gpt-oss-120b"),
        ("openrouter", "nvidia/nemotron-3.5-lightning:free"),
    ]

    seen_models: list[str] = []

    def mock_post(self, url, headers=None, json=None):
        model = (json or {}).get("model", "")
        seen_models.append(model)
        if model == "qwen/qwen3.8-27b":
            return httpx.Response(
                429,
                headers={"retry-after": "12", "x-ratelimit-remaining-tokens": "0", "x-ratelimit-remaining-requests": "90"},
                json={"error": {"message": "Rate limit reached"}},
            )
        return httpx.Response(
            200,
            headers={"x-ratelimit-remaining-tokens": "7800", "x-ratelimit-remaining-requests": "98"},
            json={
                "model": model,
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Served by secondary Groq"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
            },
        )

    with patch.object(httpx.Client, "post", mock_post):
        text, used = llm_service.generate_chat_completion([{"role": "user", "content": "Hi"}], settings)
        assert text == "Served by secondary Groq"
        assert used == "openai/gpt-oss-120b"
        assert llm_service.get_provider_cooldown_reason("groq", "qwen/qwen3.8-27b") == "rate_limit"
        assert llm_service.get_provider_cooldown_reason("groq", "openai/gpt-oss-120b") is None

        # Second call skips cooled-down qwen3.8-27b and goes straight to gpt-oss-120b
        text2, used2 = llm_service.generate_chat_completion([{"role": "user", "content": "Hi 2"}], settings)
        assert used2 == "openai/gpt-oss-120b"

    assert seen_models == ["qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-120b"]
    snapshots = llm_service.get_rate_limit_snapshots()
    assert snapshots["groq:qwen/qwen3.8-27b"]["remaining_tokens"] == "0"
    assert snapshots["groq:openai/gpt-oss-120b"]["remaining_tokens"] == "7800"

    llm_service.reset_provider_cooldowns()
    llm_service.close_http_clients()


def test_large_doc_short_summary_single_pass_sampling_and_compact_headers(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "phase8_large_summary.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)

    user = AuthenticatedUser(id=uuid4(), email="summary@example.com")
    with SessionLocal() as db:
        doc = Document(
            user_id=user.id,
            title="Large AI Engineering PDF",
            original_filename="AI_Engineering_Interview_Questions_and_Answers.pdf",
            file_type="pdf",
            processing_status="completed",
            total_pages=20,
        )
        db.add(doc)
        db.flush()
        for i in range(20):
            db.add(
                DocumentChunk(
                    document_id=doc.id,
                    user_id=user.id,
                    chunk_index=i,
                    page_number=i + 1,
                    content=f"Section {i + 1}: " + ("RAG evaluation and semantic search details. " * 45),
                )
            )
        db.commit()
        doc_id = doc.id

    llm_calls = {"count": 0, "prompt_len": 0}

    def fake_chat(messages, settings, **kwargs):
        llm_calls["count"] += 1
        llm_calls["prompt_len"] = len(messages[-1]["content"])
        return (
            json.dumps(
                {
                    "overview": "Covers intro through conclusion of AI engineering.",
                    "main_topics": ["RAG", "Semantic Search"],
                    "section_summaries": [{"section_title": "Key Concepts", "summary": "Summary.", "source_numbers": [1]}],
                    "important_points": ["Compact sampling works"],
                    "key_terminology": [],
                    "important_findings": ["Single pass"],
                    "key_takeaways": ["Fast and grounded"],
                    "conclusions": ["Complete coverage"],
                    "cited_sources": [1],
                }
            ),
            "qwen/qwen3.8-27b",
        )

    monkeypatch.setattr(llm_service, "generate_chat_completion", fake_chat)

    with SessionLocal() as db:
        resp = summarization_service.summarize_documents(
            db=db,
            user=user,
            document_ids=[doc_id],
            summary_type="short",
            settings=_phase8_settings(PHASE5_BATCH_MAX_CHARS=18000),
        )

    assert llm_calls["count"] == 1  # Single LLM call instead of 4+ map-reduce calls!
    assert resp.hierarchical_batches_used == 1
    assert len(resp.citations) == 1
    assert resp.citations[0].document_id == doc_id

    # Verify compact formatting saves header chars over full format
    sample = [
        RetrievedChunk(
            chunk_id=uuid4(),
            document_id=doc_id,
            document_title="Very Long Document Title Here",
            filename="very_long_document_filename_example.pdf",
            chunk_index=0,
            page_number=1,
            content="Body text.",
        )
    ]
    full_block, _ = document_context_service.format_sources_block(sample, compact=False)
    compact_block, _ = document_context_service.format_sources_block(sample, compact=True)
    assert len(compact_block) < len(full_block)

    engine.dispose()
    dispose_engines()


def test_sse_cancellation_halts_subsequent_llm_calls_and_persists_cleanly(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "phase8_cancel.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)

    user = AuthenticatedUser(id=uuid4(), email="cancel@example.com")
    with SessionLocal() as db:
        doc = Document(
            user_id=user.id,
            title="Cancel Test Doc",
            original_filename="cancel.pdf",
            file_type="pdf",
            processing_status="completed",
            total_pages=2,
        )
        db.add(doc)
        db.flush()
        db.add(DocumentChunk(document_id=doc.id, user_id=user.id, chunk_index=0, page_number=1, content="Test content"))
        db.commit()

    cancel_event = threading.Event()
    calls = {"count": 0}

    def fake_structured(messages, schema_cls, settings, **kwargs):
        calls["count"] += 1
        # Simulate user clicking Stop right after first LLM call completes
        cancel_event.set()
        return schema_cls(research_objective="Cancelled test", key_concepts=["test"]), "qwen/qwen3.8-27b"

    monkeypatch.setattr(llm_service, "generate_structured_json", fake_structured)

    with SessionLocal() as db:
        events_raw = list(
            agent_service.stream_research_session(
                db=db,
                user=user,
                payload=AgentResearchRequest(query="Investigate cancellation behavior"),
                settings=_phase8_settings(),
                cancel_event=cancel_event,
            )
        )

    joined = "".join(events_raw)
    assert calls["count"] == 1  # No subsequent LLM call after cancellation!
    assert "event: complete" not in joined
    assert '"cancelled": true' in joined
    assert "Research run cancelled by user." in joined

    with SessionLocal() as db:
        listed = agent_service.list_sessions(db, user)
        assert listed.total == 1
        assert listed.items[0].status == "failed"

    engine.dispose()
    dispose_engines()


def test_two_document_comparison_citations_and_ownership_isolation(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "phase8_compare.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)

    user_a = AuthenticatedUser(id=uuid4(), email="owner@example.com")
    user_b = AuthenticatedUser(id=uuid4(), email="other@example.com")

    with SessionLocal() as db:
        doc_a1 = Document(user_id=user_a.id, title="Paper A", original_filename="paper_a.pdf", file_type="pdf", processing_status="completed", total_pages=4)
        doc_a2 = Document(user_id=user_a.id, title="Paper B", original_filename="paper_b.pdf", file_type="pdf", processing_status="completed", total_pages=5)
        doc_b1 = Document(user_id=user_b.id, title="Bob Private", original_filename="bob.pdf", file_type="pdf", processing_status="completed", total_pages=2)
        db.add_all([doc_a1, doc_a2, doc_b1])
        db.flush()
        db.add_all([
            DocumentChunk(document_id=doc_a1.id, user_id=user_a.id, chunk_index=0, page_number=1, content="Paper A uses cosine similarity with MiniLM embeddings.", embedding=[1.0] + [0.0] * 383),
            DocumentChunk(document_id=doc_a2.id, user_id=user_a.id, chunk_index=0, page_number=2, content="Paper B uses BM25 keyword search without dense embeddings.", embedding=[0.0, 1.0] + [0.0] * 382),
            DocumentChunk(document_id=doc_b1.id, user_id=user_b.id, chunk_index=0, page_number=1, content="Private secret text.", embedding=[1.0] + [0.0] * 383),
        ])
        db.commit()
        a1_id, a2_id, b1_id = doc_a1.id, doc_a2.id, doc_b1.id

    def fake_chat(messages, settings, **kwargs):
        return (
            json.dumps(
                {
                    "overview": "Paper A focuses on dense retrieval while Paper B focuses on lexical BM25.",
                    "similarities": [{"point": "Both support document search", "details": "Information retrieval", "source_numbers": [1, 2]}],
                    "differences": [{"point": "Retrieval mechanism", "details": "Dense MiniLM vs BM25", "source_numbers": [1, 2]}],
                    "conflicting_information": [],
                    "missing_information": {"missing_in_first": ["BM25"], "missing_in_second": ["Dense embeddings"]},
                    "important_observations": ["Complementary strengths"],
                    "final_summary": "Hybrid combines both approaches.",
                    "cited_sources": [1, 2],
                }
            ),
            "qwen/qwen3.8-27b",
        )

    monkeypatch.setattr(llm_service, "generate_chat_completion", fake_chat)

    app = create_app(_phase8_settings(DATABASE_URL=f"sqlite:///{db_path.as_posix()}"))
    app.dependency_overrides[get_current_user] = lambda: user_a
    client = TestClient(app)

    # Valid 2-document comparison
    resp = client.post("/api/v1/documents/compare", json={"document_ids": [str(a1_id), str(a2_id)]})
    assert resp.status_code == 201
    data = resp.json()
    assert data["document_titles"] == ["Paper A", "Paper B"]
    assert {c["filename"] for c in data["citations"]} == {"paper_a.pdf", "paper_b.pdf"}

    # Cross-user ownership enforcement -> 404
    bad_owner = client.post("/api/v1/documents/compare", json={"document_ids": [str(a1_id), str(b1_id)]})
    assert bad_owner.status_code == 404

    # Duplicate doc IDs rejected -> 422
    dup = client.post("/api/v1/documents/compare", json={"document_ids": [str(a1_id), str(a1_id)]})
    assert dup.status_code == 422

    engine.dispose()
    dispose_engines()


def test_per_user_rate_limit_and_bounded_upload_size(tmp_path: Path) -> None:
    from fastapi import HTTPException

    reset_rate_limits()
    # User A hits limit on 3rd request within window; User B remains unaffected
    check_rate_limit("test_scope", "user-a", max_requests=2, window_seconds=60.0)
    check_rate_limit("test_scope", "user-a", max_requests=2, window_seconds=60.0)
    with pytest.raises(HTTPException) as exc_info:
        check_rate_limit("test_scope", "user-a", max_requests=2, window_seconds=60.0)
    assert exc_info.value.status_code == 429
    assert "Retry-After" in (exc_info.value.headers or {})

    check_rate_limit("test_scope", "user-b", max_requests=2, window_seconds=60.0)
    reset_rate_limits()

    # Upload exceeding MAX_UPLOAD_SIZE_MB rejected with 413 cleanly
    db_path = tmp_path / "phase8_upload.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    user = AuthenticatedUser(id=uuid4(), email="up@example.com")
    app = create_app(_phase8_settings(DATABASE_URL=f"sqlite:///{db_path.as_posix()}", MAX_UPLOAD_SIZE_MB=1))
    app.dependency_overrides[get_current_user] = lambda: user
    client = TestClient(app)

    oversized = b"x" * (1024 * 1024 + 10)
    resp = client.post("/api/v1/documents/upload", files={"files": ("big.txt", oversized, "text/plain")})
    assert resp.status_code == 413

    engine.dispose()
    dispose_engines()
    reset_rate_limits()
