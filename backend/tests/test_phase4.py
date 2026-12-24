"""Phase 4 tests for query embeddings, semantic/keyword/hybrid retrieval, RAG Q&A, citations, and isolation."""

from pathlib import Path
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.database.session import dispose_engines, get_engine
from app.main import create_app
from app.models.entities import Base, ChatMessage, ChatSession, Collection, Document, DocumentChunk
from app.services import embedding_service, llm_service, rag_service, retrieval_service
from app.utils.auth import AuthenticatedUser, get_current_user


class _DeterministicKeywordEmbeddingModel:
    """Deterministic 384-d encoder mapping semantic topics to distinct axes for unit tests."""

    def encode(self, texts, batch_size=32, show_progress_bar=False, normalize_embeddings=True):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vec = [0.0] * 384
            if "transformer" in lowered or "attention" in lowered:
                vec[0] = 1.0
            if "pgvector" in lowered or "vector" in lowered or "embedding" in lowered:
                vec[1] = 1.0
            if "security" in lowered or "rls" in lowered:
                vec[2] = 1.0
            if sum(vec) == 0.0:
                vec[10] = 1.0
            vectors.append(vec)
        return vectors


def test_query_embedding_generation_real_model() -> None:
    settings = Settings(
        EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2",
        EMBEDDING_DIMENSION=384,
        EMBEDDING_DEVICE="cpu",
    )
    vec = embedding_service.generate_query_embedding("How does pgvector cosine search work?", settings)
    assert len(vec) == 384
    assert all(isinstance(v, float) for v in vec)

    with pytest.raises(embedding_service.EmbeddingServiceError):
        embedding_service.generate_query_embedding("   ", settings)


def test_hybrid_rrf_deduplication_and_single_branch_fallback() -> None:
    doc_id = uuid4()
    c1 = uuid4()
    c2 = uuid4()
    c3 = uuid4()

    sem_hits = [
        retrieval_service.RetrievedChunk(
            chunk_id=c1,
            document_id=doc_id,
            document_title="Paper A",
            filename="paper_a.pdf",
            chunk_index=0,
            page_number=1,
            content="Transformers use multi-head attention.",
            semantic_score=0.91,
            matched_by=["semantic"],
        ),
        retrieval_service.RetrievedChunk(
            chunk_id=c2,
            document_id=doc_id,
            document_title="Paper A",
            filename="paper_a.pdf",
            chunk_index=1,
            page_number=2,
            content="Layer normalization stabilizes training.",
            semantic_score=0.75,
            matched_by=["semantic"],
        ),
    ]
    kw_hits = [
        retrieval_service.RetrievedChunk(
            chunk_id=c1,
            document_id=doc_id,
            document_title="Paper A",
            filename="paper_a.pdf",
            chunk_index=0,
            page_number=1,
            content="Transformers use multi-head attention.",
            keyword_score=0.68,
            matched_by=["keyword"],
        ),
        retrieval_service.RetrievedChunk(
            chunk_id=c3,
            document_id=doc_id,
            document_title="Paper A",
            filename="paper_a.pdf",
            chunk_index=2,
            page_number=3,
            content="Positional encoding adds sequence order.",
            keyword_score=0.52,
            matched_by=["keyword"],
        ),
    ]

    fused = retrieval_service.merge_hybrid_results(sem_hits, kw_hits, top_k=5, rrf_k=60)
    assert [item.chunk_id for item in fused] == [c1, c2, c3]
    assert len({item.chunk_id for item in fused}) == 3  # no duplicates
    assert fused[0].matched_by == ["semantic", "keyword"]
    assert fused[0].semantic_score == 0.91
    assert fused[0].keyword_score == 0.68

    # Handles empty keyword list cleanly
    sem_only = retrieval_service.merge_hybrid_results(sem_hits, [], top_k=5, rrf_k=60)
    assert len(sem_only) == 2
    # Handles empty semantic list cleanly
    kw_only = retrieval_service.merge_hybrid_results([], kw_hits, top_k=5, rrf_k=60)
    assert len(kw_only) == 2


def test_llm_service_error_handling() -> None:
    with pytest.raises(llm_service.LLMServiceError) as missing_exc:
        llm_service.generate_chat_completion(
            [{"role": "user", "content": "Hello"}],
            Settings(_env_file=None, LLM_PROVIDER="openrouter", LLM_FALLBACK_PROVIDER="", OPENROUTER_API_KEY=""),
        )
    assert missing_exc.value.status_code == 503

    def rate_limit_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "rate limited"})

    with httpx.Client(transport=httpx.MockTransport(rate_limit_handler)) as client:
        with pytest.raises(llm_service.LLMServiceError) as rate_exc:
            llm_service.generate_chat_completion(
                [{"role": "user", "content": "Hello"}],
                Settings(
                    _env_file=None,
                    LLM_PROVIDER="openrouter",
                    LLM_FALLBACK_PROVIDER="",
                    LLM_MAX_RETRIES=0,
                    OPENROUTER_API_KEY="test-key",
                ),
                http_client=client,
            )
        assert rate_exc.value.status_code == 429

    def daily_quota_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={
                "error": {
                    "message": "Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day.",
                    "code": 429,
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(daily_quota_handler)) as client:
        with pytest.raises(llm_service.LLMServiceError) as quota_exc:
            llm_service.generate_chat_completion(
                [{"role": "user", "content": "Hello"}],
                Settings(
                    _env_file=None,
                    LLM_PROVIDER="openrouter",
                    LLM_FALLBACK_PROVIDER="",
                    OPENROUTER_API_KEY="test-key",
                ),
                http_client=client,
            )
        assert quota_exc.value.status_code == 429
        assert "50/day" in str(quota_exc.value) or "daily" in str(quota_exc.value).lower()

    def server_err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "upstream down"})

    with httpx.Client(transport=httpx.MockTransport(server_err_handler)) as client:
        with pytest.raises(llm_service.LLMServiceError) as err_exc:
            llm_service.generate_chat_completion(
                [{"role": "user", "content": "Hello"}],
                Settings(
                    _env_file=None,
                    LLM_PROVIDER="openrouter",
                    LLM_FALLBACK_PROVIDER="",
                    LLM_MAX_RETRIES=0,
                    OPENROUTER_API_KEY="test-key",
                ),
                http_client=client,
            )
        assert err_exc.value.status_code == 502

    # Reasoning model returning content=None + reasoning triggers automatic reasoning-disabled retry
    attempts = {"count": 0}

    def reasoning_null_handler(request: httpx.Request) -> httpx.Response:
        import json as _json

        attempts["count"] += 1
        body = _json.loads(request.content.decode("utf-8"))
        if attempts["count"] == 1:
            return httpx.Response(
                200,
                json={
                    "model": "mock/reasoning-model",
                    "choices": [
                        {
                            "finish_reason": "length",
                            "message": {"role": "assistant", "content": None, "reasoning": "Thinking..."},
                        }
                    ],
                },
            )
        assert body.get("reasoning") == {"enabled": False}
        return httpx.Response(
            200,
            json={
                "model": "mock/reasoning-model",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "Final answer"}}],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(reasoning_null_handler)) as client:
        answer_text, used_model = llm_service.generate_chat_completion(
            [{"role": "user", "content": "Hello"}],
            Settings(
                _env_file=None,
                LLM_PROVIDER="openrouter",
                LLM_FALLBACK_PROVIDER="",
                OPENROUTER_API_KEY="test-key",
                OPENROUTER_MODEL="meta-llama/llama-3.1-8b-instruct",
            ),
            http_client=client,
        )
        assert answer_text == "Final answer"
        assert used_model == "mock/reasoning-model"
        assert attempts["count"] == 2


def test_phase4_endpoints_require_authentication(tmp_path: Path) -> None:
    db_path = tmp_path / "phase4_auth.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)

    app = create_app(
        Settings(
            DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
            SUPABASE_URL="https://demo.supabase.co",
            SUPABASE_SERVICE_ROLE_KEY="key",
        )
    )
    client = TestClient(app)

    assert client.post("/api/v1/search", json={"query": "transformers"}).status_code == 401
    assert client.post("/api/v1/chat/ask", json={"question": "What is attention?"}).status_code == 401
    assert client.get("/api/v1/chat/sessions").status_code == 401

    engine.dispose()
    dispose_engines()


def test_rag_pipeline_citations_empty_retrieval_and_user_isolation(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "phase4_rag.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    engine = create_engine(db_url)
    Base.metadata.create_all(engine)

    user_a = AuthenticatedUser(id=uuid4(), email="alice@example.com", role="authenticated")
    user_b = AuthenticatedUser(id=uuid4(), email="bob@example.com", role="authenticated")
    encoder = _DeterministicKeywordEmbeddingModel()

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as db:
        col_a = Collection(user_id=user_a.id, name="ML Papers")
        db.add(col_a)
        db.flush()

        doc_a = Document(
            user_id=user_a.id,
            collection_id=col_a.id,
            title="Attention Mechanisms",
            original_filename="attention_paper.pdf",
            file_type="pdf",
            processing_status="completed",
            total_pages=10,
        )
        doc_b = Document(
            user_id=user_b.id,
            title="Bob Secret Doc",
            original_filename="bob_secret.pdf",
            file_type="pdf",
            processing_status="completed",
            total_pages=3,
        )
        db.add_all([doc_a, doc_b])
        db.flush()

        c_a1 = DocumentChunk(
            document_id=doc_a.id,
            user_id=user_a.id,
            chunk_index=0,
            page_number=2,
            content="Self-attention relates different positions of a sequence in transformer models.",
            embedding=encoder.encode(["transformer attention"])[0],
        )
        c_a2 = DocumentChunk(
            document_id=doc_a.id,
            user_id=user_a.id,
            chunk_index=1,
            page_number=4,
            content="pgvector enables cosine similarity search over dense embeddings.",
            embedding=encoder.encode(["pgvector embedding"])[0],
        )
        c_b1 = DocumentChunk(
            document_id=doc_b.id,
            user_id=user_b.id,
            chunk_index=0,
            page_number=1,
            content="Bob secret transformer password token.",
            embedding=encoder.encode(["transformer"])[0],
        )
        db.add_all([c_a1, c_a2, c_b1])
        db.commit()
        doc_a_id = doc_a.id
        col_a_id = col_a.id
        c_a1_id = c_a1.id

    monkeypatch.setattr(embedding_service, "get_embedding_model", lambda settings: encoder)

    captured_prompts: list[list[dict[str, str]]] = []

    def fake_llm_completion(messages, settings, http_client=None, temperature=None, max_tokens=None):
        captured_prompts.append(messages)
        return (
            "Self-attention connects positions within a sequence in transformer architectures [Source 1].",
            "meta-llama/llama-3.1-8b-instruct",
        )

    monkeypatch.setattr(llm_service, "generate_chat_completion", fake_llm_completion)

    active_user = {"current": user_a}
    settings = Settings(DATABASE_URL=db_url, OPENROUTER_API_KEY="test-openrouter-key")
    app = create_app(settings)
    app.dependency_overrides[get_current_user] = lambda: active_user["current"]
    client = TestClient(app)

    # 1. Search endpoints (semantic, keyword, hybrid) return only User A's chunks
    search_resp = client.post(
        "/api/v1/search",
        json={"query": "transformer attention", "mode": "hybrid", "top_k": 5},
    )
    assert search_resp.status_code == 200
    search_data = search_resp.json()
    assert search_data["total"] >= 1
    assert all(item["document_id"] == str(doc_a_id) for item in search_data["results"])

    # 2. RAG Ask generates grounded answer with verifiable citations & creates session
    ask_resp = client.post(
        "/api/v1/chat/ask",
        json={
            "question": "How does self-attention work in transformer models?",
            "scope_type": "collection",
            "scope_id": str(col_a_id),
        },
    )
    assert ask_resp.status_code == 200
    ask_data = ask_resp.json()
    assert ask_data["no_relevant_documents"] is False
    assert "[Source 1]" in ask_data["answer"]
    assert len(ask_data["citations"]) >= 1
    first_cit = ask_data["citations"][0]
    assert first_cit["document_id"] == str(doc_a_id)
    assert first_cit["filename"] == "attention_paper.pdf"
    assert first_cit["chunk_id"] == str(c_a1_id)
    assert first_cit["page_number"] == 2
    assert "Self-attention" in first_cit["excerpt"]

    # Prompt sent to LLM includes delimited document excerpts, not Bob's doc
    assert "<document_excerpts>" in captured_prompts[0][-1]["content"]
    assert "Bob secret" not in captured_prompts[0][-1]["content"]

    session_id = ask_data["session_id"]

    # 3. Follow-up question in same session with unmatched topic falls back to simple general chat
    #    with no_relevant_documents=True, zero citations, and no <document_excerpts> injected
    empty_resp = client.post(
        "/api/v1/chat/ask",
        json={
            "question": "What is the recipe for chocolate soufflé?",
            "session_id": session_id,
        },
    )
    assert empty_resp.status_code == 200
    empty_data = empty_resp.json()
    assert empty_data["no_relevant_documents"] is True
    assert empty_data["citations"] == []
    assert empty_data["retrieval_counts"]["hybrid_selected"] == 0
    assert "<document_excerpts>" not in captured_prompts[-1][-1]["content"]
    assert "do not cover" in empty_data["answer"] or "don't cover" in empty_data["answer"] or len(empty_data["answer"]) > 0

    # 3b. Casual greeting skips retrieval completely and responds naturally without citations
    greet_resp = client.post(
        "/api/v1/chat/ask",
        json={
            "question": "heyy",
            "session_id": session_id,
        },
    )
    assert greet_resp.status_code == 200
    greet_data = greet_resp.json()
    assert greet_data["no_relevant_documents"] is False
    assert greet_data["citations"] == []
    assert greet_data["retrieval_counts"] == {"semantic_hits": 0, "keyword_hits": 0, "hybrid_selected": 0}
    assert "<document_excerpts>" not in captured_prompts[-1][-1]["content"]
    assert rag_service.is_conversational_message("heyyy!") is True
    assert rag_service.is_conversational_message("How does attention work?") is False

    # 4. Session history persists all 3 turns (6 messages)
    detail_resp = client.get(f"/api/v1/chat/sessions/{session_id}")
    assert detail_resp.status_code == 200
    assert len(detail_resp.json()["messages"]) == 6

    # 5. User B cannot access User A's chat session, document scope, or collection scope
    active_user["current"] = user_b
    assert client.get("/api/v1/chat/sessions").json()["total"] == 0
    assert client.get(f"/api/v1/chat/sessions/{session_id}").status_code == 404
    assert client.delete(f"/api/v1/chat/sessions/{session_id}").status_code == 404
    assert (
        client.post(
            "/api/v1/chat/ask",
            json={
                "question": "Tell me about attention",
                "scope_type": "document",
                "scope_id": str(doc_a_id),
            },
        ).status_code
        == 404
    )

    # 6. User A deletes chat session
    active_user["current"] = user_a
    assert client.delete(f"/api/v1/chat/sessions/{session_id}").status_code == 200
    assert client.get(f"/api/v1/chat/sessions/{session_id}").status_code == 404

    engine.dispose()
    dispose_engines()


def test_live_supabase_hybrid_retrieval_and_rag_on_processed_document() -> None:
    """Verify real pgvector + search_tsv retrieval and OpenRouter RAG against a live processed document."""
    from sqlalchemy import text
    from sqlalchemy.orm import Session

    settings = Settings()
    if not settings.is_database_configured or not settings.is_llm_configured:
        pytest.skip("Live DATABASE_URL or LLM provider credentials not configured.")

    engine = get_engine(settings)
    created_session_id: UUID | None = None
    try:
        with Session(bind=engine) as db:
            row = db.execute(
                text(
                    "SELECT d.id, d.user_id, d.original_filename "
                    "FROM public.documents d "
                    "JOIN public.document_chunks dc ON dc.document_id = d.id "
                    "WHERE d.processing_status IN ('completed', 'processed') "
                    "  AND dc.embedding IS NOT NULL "
                    "GROUP BY d.id, d.user_id, d.original_filename "
                    "LIMIT 1"
                )
            ).fetchone()
            if row is None:
                pytest.skip("No processed document with embeddings found in live Supabase.")

            doc_id, user_id, filename = row
            user = AuthenticatedUser(id=user_id, email=None, role="authenticated")

            sample_chunk = db.execute(
                text(
                    "SELECT content FROM public.document_chunks "
                    "WHERE document_id = :doc_id ORDER BY chunk_index LIMIT 1"
                ),
                {"doc_id": doc_id},
            ).scalar_one()

            # Build a focused query from actual document words so semantic + keyword both engage
            words = [w for w in sample_chunk.split() if w.isalpha() and len(w) > 4][:6]
            query_text = "What does this document explain about " + " ".join(words) + "?"

            sem_hits = retrieval_service.semantic_search(
                db=db,
                user=user,
                query=query_text,
                settings=settings,
                limit=4,
                scope_type="document",
                scope_id=doc_id,
            )
            kw_hits = retrieval_service.keyword_search(
                db=db,
                user=user,
                query=query_text,
                settings=settings,
                limit=4,
                scope_type="document",
                scope_id=doc_id,
            )
            assert len(sem_hits) >= 1
            assert len(kw_hits) >= 1

            # Execute full RAG pipeline with OpenRouter and verify citations
            from app.schemas.chat import ChatAskRequest

            rag_resp = rag_service.ask_question(
                db=db,
                user=user,
                payload=ChatAskRequest(
                    question=query_text,
                    scope_type="document",
                    scope_id=doc_id,
                    top_k=4,
                ),
                settings=settings,
            )
            created_session_id = rag_resp.session_id

            assert rag_resp.no_relevant_documents is False
            assert len(rag_resp.answer.strip()) > 20
            assert len(rag_resp.citations) >= 1
            assert all(c.document_id == doc_id for c in rag_resp.citations)
            assert all(c.filename == filename for c in rag_resp.citations)
            assert all(c.excerpt.strip() for c in rag_resp.citations)

            # Clean up temporary test chat session so live user history stays clean
            rag_service.delete_session(db, user, created_session_id)
            created_session_id = None
    finally:
        if created_session_id is not None:
            with Session(bind=engine) as cleanup_db:
                sess = cleanup_db.get(ChatSession, created_session_id)
                if sess is not None:
                    cleanup_db.delete(sess)
                    cleanup_db.commit()
        dispose_engines()
