"""Phase 11 Step 4 tests for intent-aware RAG Chat, diversity, neighbor expansion, strict citations, and budget disclosure."""

from pathlib import Path
from uuid import uuid4

import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.models.entities import Base, Document, DocumentChunk
from app.schemas.chat import ChatAskRequest
from app.services import llm_service, rag_service
from app.utils.auth import AuthenticatedUser


class _DummyEmbedModel:
    def encode(self, texts, normalize_embeddings=True, **kwargs):
        return np.array([[1.0] + [0.0] * 383 for _ in texts])


def test_query_intent_classification_and_adaptive_plans() -> None:
    settings = Settings(_env_file=None, OPENROUTER_API_KEY="k")

    assert rag_service.classify_query_intent("hey thanks!") == "conversational"
    assert rag_service.classify_query_intent("What is the dataset size?") == "factual"
    assert rag_service.classify_query_intent("Explain the concept of cosine similarity") == "conceptual"
    assert rag_service.classify_query_intent("What is the latency equation and hyperparameter config for HNSW?") == "technical"
    assert rag_service.classify_query_intent("Analyze the limitations and implications of dense indexing") == "analytical"
    assert rag_service.classify_query_intent("Compare BM25 versus dense retrieval across documents") == "comparative"
    assert (
        rag_service.classify_query_intent("What recall@10 did MiniLM achieve? Also, what limitations were reported on page 8?")
        == "multi_part"
    )

    factual_plan = rag_service.get_retrieval_plan("factual", None, settings)
    technical_plan = rag_service.get_retrieval_plan("technical", None, settings)
    comparative_plan = rag_service.get_retrieval_plan("comparative", None, settings)
    custom_plan = rag_service.get_retrieval_plan("comparative", 4, settings)

    assert factual_plan["top_k"] < technical_plan["top_k"] <= comparative_plan["top_k"]
    assert factual_plan["expand_neighbors"] is False
    assert technical_plan["expand_neighbors"] is True
    assert comparative_plan["max_tokens"] >= 2000
    assert custom_plan["top_k"] == 4


def test_rag_multidoc_diversity_neighbors_strict_citations_and_budget_note(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "phase11_rag.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    user_a = AuthenticatedUser(id=uuid4(), email="alice@example.com", role="authenticated")
    user_b = AuthenticatedUser(id=uuid4(), email="bob@example.com", role="authenticated")

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as db:
        doc1 = Document(user_id=user_a.id, title="Dense Study", original_filename="dense.pdf", file_type="pdf", processing_status="completed", total_pages=4)
        doc2 = Document(user_id=user_a.id, title="BM25 Study", original_filename="bm25.pdf", file_type="pdf", processing_status="completed", total_pages=2)
        doc_b = Document(user_id=user_b.id, title="Private Doc", original_filename="secret.pdf", file_type="pdf", processing_status="completed", total_pages=1)
        db.add_all([doc1, doc2, doc_b])
        db.flush()

        db.add_all(
            [
                DocumentChunk(document_id=doc1.id, user_id=user_a.id, chunk_index=0, page_number=1, content="Dense retrieval architecture intro: encodes text with 384-d MiniLM vectors.", embedding=[1.0] + [0.0] * 383),
                DocumentChunk(document_id=doc1.id, user_id=user_a.id, chunk_index=1, page_number=2, content="Dense retrieval benchmark latency is 22ms p95 with 94.2% recall@10 on MS MARCO.", embedding=[0.99] + [0.0] * 383),
                DocumentChunk(document_id=doc1.id, user_id=user_a.id, chunk_index=2, page_number=3, content="Continuation of dense retrieval benchmark: cosine threshold 0.25 with RRF k=60.", embedding=[0.98] + [0.0] * 383),
                DocumentChunk(document_id=doc2.id, user_id=user_a.id, chunk_index=0, page_number=1, content="BM25 lexical baseline achieves 9ms latency on MS MARCO with exact term frequencies.", embedding=[0.92] + [0.0] * 383),
                DocumentChunk(document_id=doc_b.id, user_id=user_b.id, chunk_index=0, page_number=1, content="Confidential user B benchmark latency 999ms secret.", embedding=[1.0] + [0.0] * 383),
            ]
        )
        db.commit()

        captured = {}

        def fake_llm(messages, settings, http_client=None, temperature=None, max_tokens=None):
            captured["system"] = messages[0]["content"]
            captured["user"] = messages[-1]["content"]
            captured["temperature"] = temperature
            captured["max_tokens"] = max_tokens
            return (
                "Dense retrieval achieves 94.2% recall@10 at 22ms [Source 1], while BM25 achieves 9ms [Source 4]. "
                "Claim with bogus ref [Source 99].",
                "mock-model",
            )

        monkeypatch.setattr(llm_service, "generate_chat_completion", fake_llm)
        settings = Settings(_env_file=None, DATABASE_URL=f"sqlite:///{db_path.as_posix()}", OPENROUTER_API_KEY="k")

        resp = rag_service.ask_question(
            db=db,
            user=user_a,
            payload=ChatAskRequest(question="Compare dense retrieval latency and recall versus BM25 across documents"),
            settings=settings,
            embedding_model_override=_DummyEmbedModel(),
        )

        assert resp.query_intent == "comparative"
        assert resp.retrieval_counts["distinct_documents"] == 2
        assert captured["temperature"] == 0.15
        assert captured["max_tokens"] == 2000
        assert "avoid overly stiff or dense jargon" not in captured["system"].lower()
        assert "Directly supported facts" in captured["system"]
        assert "Reasonable inferences" in captured["system"]
        assert "Not found in the documents" in captured["system"]
        assert "Confidential user B" not in captured["user"]
        # Strict validation strips [Source 99] and counts it!
        assert resp.rejected_citations_count == 1
        assert {c.source_number for c in resp.citations} == {1, 4}
        assert resp.coverage_note is not None and "2 document(s)" in resp.coverage_note

        # Zero silent fallback when LLM omits citations or gives only invalid IDs
        def no_valid_cit_llm(messages, settings, http_client=None, temperature=None, max_tokens=None):
            return "Answer referencing nonexistent [Source 77] only.", "mock-model"

        monkeypatch.setattr(llm_service, "generate_chat_completion", no_valid_cit_llm)
        bad_resp = rag_service.ask_question(
            db=db,
            user=user_a,
            payload=ChatAskRequest(question="What is the cosine threshold?"),
            settings=settings,
            embedding_model_override=_DummyEmbedModel(),
        )
        assert bad_resp.citations == []
        assert bad_resp.rejected_citations_count == 1

        # Budget truncation note is honest when PHASE5_BATCH_MAX_CHARS is tight
        tight_settings = Settings(
            _env_file=None,
            DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
            OPENROUTER_API_KEY="k",
            PHASE5_BATCH_MAX_CHARS=200,
        )
        tight_resp = rag_service.ask_question(
            db=db,
            user=user_a,
            payload=ChatAskRequest(question="Compare dense retrieval architecture and BM25 baseline"),
            settings=tight_settings,
            embedding_model_override=_DummyEmbedModel(),
        )
        assert tight_resp.coverage_note is not None
        assert "Included" in tight_resp.coverage_note and "to fit context limits" in tight_resp.coverage_note

    engine.dispose()
