"""Phase 5 tests for Summarization, Document Comparison, Study Mode, Research Intelligence, and isolation."""

import json
from pathlib import Path
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.database.session import dispose_engines, get_engine
from app.main import create_app
from app.models.entities import Base, Document, DocumentChunk, StudyMaterial
from app.services import llm_service, research_service, study_service, summarization_service
from app.utils.auth import AuthenticatedUser, get_current_user


def _seed_two_docs_for_user(db, user_id: UUID, prefix: str = "Doc"):
    doc1 = Document(
        user_id=user_id,
        title=f"{prefix} Dense Retrieval Study",
        original_filename="dense_retrieval.pdf",
        file_type="pdf",
        processing_status="completed",
        total_pages=4,
    )
    doc2 = Document(
        user_id=user_id,
        title=f"{prefix} Sparse BM25 Baseline",
        original_filename="bm25_baseline.pdf",
        file_type="pdf",
        processing_status="completed",
        total_pages=3,
    )
    unprocessed = Document(
        user_id=user_id,
        title=f"{prefix} Pending File",
        original_filename="pending.txt",
        file_type="txt",
        processing_status="uploaded",
    )
    db.add_all([doc1, doc2, unprocessed])
    db.flush()

    chunks = [
        DocumentChunk(
            document_id=doc1.id,
            user_id=user_id,
            chunk_index=0,
            page_number=1,
            content="Dense retrieval encodes queries into 384-dimensional vectors using MiniLM.",
            embedding=[0.1] * 384,
        ),
        DocumentChunk(
            document_id=doc1.id,
            user_id=user_id,
            chunk_index=1,
            page_number=3,
            content="Experiments on MS MARCO show 14% higher recall@10 than lexical baselines, though latency is slightly higher.",
            embedding=[0.2] * 384,
        ),
        DocumentChunk(
            document_id=doc2.id,
            user_id=user_id,
            chunk_index=0,
            page_number=2,
            content="BM25 relies on exact keyword term frequencies and runs with sub-10ms latency on MS MARCO.",
            embedding=[0.3] * 384,
        ),
    ]
    db.add_all(chunks)
    db.commit()
    return doc1, doc2, unprocessed


def test_phase5_endpoints_require_authentication(tmp_path: Path) -> None:
    db_path = tmp_path / "phase5_auth.db"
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

    fake_id = str(uuid4())
    assert client.post(f"/api/v1/documents/{fake_id}/summarize", json={"summary_type": "short"}).status_code == 401
    assert client.post("/api/v1/documents/compare", json={"document_ids": [fake_id, str(uuid4())]}).status_code == 401
    assert client.post("/api/v1/study/generate", json={"document_ids": [fake_id], "material_type": "mcq"}).status_code == 401
    assert client.post("/api/v1/study/grade", json={"material_id": fake_id, "answers": {}}).status_code == 401
    assert client.post("/api/v1/research/analyze", json={"document_ids": [fake_id]}).status_code == 401

    engine.dispose()
    dispose_engines()


def test_structured_json_repair_and_malformed_handling(monkeypatch) -> None:
    from pydantic import BaseModel

    class _Simple(BaseModel):
        value: int

    attempts = {"count": 0}

    def flaky_llm(messages, settings, http_client=None, temperature=None, max_tokens=None):
        attempts["count"] += 1
        if attempts["count"] == 1:
            return "Here is JSON: {bad json", "test-model"
        return '```json\n{"value": 42}\n```', "test-model"

    monkeypatch.setattr(llm_service, "generate_chat_completion", flaky_llm)
    parsed, model = llm_service.generate_structured_json(
        [{"role": "user", "content": "test"}],
        _Simple,
        Settings(OPENROUTER_API_KEY="key"),
    )
    assert parsed.value == 42
    assert attempts["count"] == 2

    def always_bad_llm(messages, settings, http_client=None, temperature=None, max_tokens=None):
        return "not json at all", "test-model"

    monkeypatch.setattr(llm_service, "generate_chat_completion", always_bad_llm)
    with pytest.raises(llm_service.LLMServiceError) as exc_info:
        llm_service.generate_structured_json(
            [{"role": "user", "content": "test"}],
            _Simple,
            Settings(OPENROUTER_API_KEY="key"),
        )
    assert exc_info.value.status_code == 502


def test_summarization_short_hierarchical_empty_and_citations(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "phase5_summary.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    engine = create_engine(db_url)
    Base.metadata.create_all(engine)

    user_a = AuthenticatedUser(id=uuid4(), email="alice@example.com", role="authenticated")
    user_b = AuthenticatedUser(id=uuid4(), email="bob@example.com", role="authenticated")

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as db:
        doc1, doc2, unprocessed = _seed_two_docs_for_user(db, user_a.id)
        doc1_id = doc1.id
        doc2_id = doc2.id
        unprocessed_id = unprocessed.id

    def fake_llm(messages, settings, http_client=None, temperature=None, max_tokens=None):
        prompt = messages[-1]["content"]
        if "Extract a faithful structured digest" in prompt:
            return (
                json.dumps(
                    {
                        "section_title": "Section Batch",
                        "summary": "Covers dense retrieval vectors and MS MARCO recall.",
                        "key_points": ["384-d embeddings"],
                        "findings": ["14% higher recall@10"],
                        "terminology": [{"term": "MiniLM", "definition": "Compact sentence encoder"}],
                        "cited_sources": [1],
                    }
                ),
                "meta-llama/llama-3.1-8b-instruct",
            )
        return (
            json.dumps(
                {
                    "overview": "This document evaluates 384-d MiniLM dense retrieval on MS MARCO.",
                    "main_topics": ["Dense Retrieval", "Recall Evaluation"],
                    "section_summaries": [
                        {
                            "section_title": "Architecture & Results",
                            "summary": "MiniLM achieves 14% higher recall@10 with slightly higher latency.",
                            "source_numbers": [1, 2],
                        }
                    ],
                    "important_points": ["Uses 384-d vectors", "Evaluated on MS MARCO"],
                    "key_terminology": [{"term": "Dense Retrieval", "definition": "Vector similarity search"}],
                    "important_findings": ["14% higher recall@10 over lexical baseline"],
                    "key_takeaways": ["Higher recall trades off slightly higher latency"],
                    "conclusions": ["Dense vectors improve recall on MS MARCO."],
                    "cited_sources": [1, 2],
                }
            ),
            "meta-llama/llama-3.1-8b-instruct",
        )

    monkeypatch.setattr(llm_service, "generate_chat_completion", fake_llm)

    active_user = {"current": user_a}
    # Force hierarchical multi-batch mode with small PHASE5_BATCH_MAX_CHARS when >1 chunk
    settings = Settings(
        DATABASE_URL=db_url,
        OPENROUTER_API_KEY="test-key",
        PHASE5_BATCH_MAX_CHARS=2000,
    )
    app = create_app(settings)
    app.dependency_overrides[get_current_user] = lambda: active_user["current"]
    client = TestClient(app)

    # 1. Single-document short summary
    resp = client.post(f"/api/v1/documents/{doc1_id}/summarize", json={"summary_type": "short"})
    assert resp.status_code == 201
    data = resp.json()
    assert data["summary_type"] == "short"
    assert len(data["citations"]) == 2
    assert data["citations"][0]["filename"] == "dense_retrieval.pdf"
    assert data["citations"][0]["page_number"] == 1
    assert data["citations"][1]["page_number"] == 3

    # 2. Unprocessed/empty document returns 400
    bad_resp = client.post(f"/api/v1/documents/{unprocessed_id}/summarize", json={"summary_type": "short"})
    assert bad_resp.status_code == 400

    # 3. Long-document hierarchical multi-batch summary (200 chars forces >1 batch)
    with SessionLocal() as db:
        long_summary = summarization_service.summarize_documents(
            db=db,
            user=user_a,
            document_ids=[doc1_id, doc2_id],
            summary_type="detailed",
            settings=Settings(DATABASE_URL=db_url, OPENROUTER_API_KEY="k", PHASE5_BATCH_MAX_CHARS=200),
        )
        assert long_summary.hierarchical_batches_used >= 2
        assert len(long_summary.document_ids) == 2

    # 4. Cross-user isolation
    active_user["current"] = user_b
    assert client.get("/api/v1/documents/summaries").json() == []
    assert client.post(f"/api/v1/documents/{doc1_id}/summarize", json={"summary_type": "short"}).status_code == 404
    assert client.delete(f"/api/v1/documents/summaries/{data['id']}").status_code == 404

    engine.dispose()
    dispose_engines()


def test_comparison_study_and_research_workflows_with_isolation(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "phase5_workflows.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    engine = create_engine(db_url)
    Base.metadata.create_all(engine)

    user_a = AuthenticatedUser(id=uuid4(), email="alice@example.com", role="authenticated")
    user_b = AuthenticatedUser(id=uuid4(), email="bob@example.com", role="authenticated")

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as db:
        doc1, doc2, _ = _seed_two_docs_for_user(db, user_a.id)
        doc1_id, doc2_id = doc1.id, doc2.id

    def fake_llm(messages, settings, http_client=None, temperature=None, max_tokens=None):
        prompt = messages[-1]["content"]
        if "Target: Document A" in prompt:
            return (
                json.dumps(
                    {
                        "document_type": "research_paper",
                        "scope_summary": "Evaluates 384-d MiniLM dense retrieval on MS MARCO.",
                        "fields": [
                            {"dimension": "Proposed methodology", "value": "Dense 384-d MiniLM embeddings", "source_numbers": [1]},
                            {"dimension": "Quantitative results", "value": "14% higher recall@10 on MS MARCO", "source_numbers": [2]},
                        ],
                        "key_metrics_and_results": ["14% higher recall@10 [Source 2]"],
                        "strengths": ["Higher semantic recall [Source 2]"],
                        "limitations": ["Slightly higher latency [Source 2]"],
                        "unique_topics": ["384-d embeddings"],
                        "cited_sources": [1, 2],
                    }
                ),
                "meta-llama/llama-3.1-8b-instruct",
            )
        if "Target: Document B" in prompt:
            return (
                json.dumps(
                    {
                        "document_type": "research_paper",
                        "scope_summary": "Evaluates sparse BM25 lexical baseline on MS MARCO.",
                        "fields": [
                            {"dimension": "Proposed methodology", "value": "Exact keyword BM25 scoring", "source_numbers": [3]},
                            {"dimension": "Quantitative results", "value": "Sub-10ms latency on MS MARCO", "source_numbers": [3]},
                        ],
                        "key_metrics_and_results": ["sub-10ms latency [Source 3]"],
                        "strengths": ["Very low latency [Source 3]"],
                        "limitations": ["Not found in the provided document."],
                        "unique_topics": ["Exact term frequency"],
                        "cited_sources": [3],
                    }
                ),
                "meta-llama/llama-3.1-8b-instruct",
            )
        if "<document_a_profile>" in prompt:
            return (
                json.dumps(
                    {
                        "overview": "Doc A studies dense vector retrieval; Doc B evaluates sparse BM25.",
                        "side_by_side": [
                            {
                                "dimension": "Retrieval Mechanism",
                                "document_a": "384-d MiniLM dense vectors [Source 1]",
                                "document_b": "Exact keyword BM25 term frequencies [Source 3]",
                                "key_difference": "Semantic vectors vs lexical match",
                                "source_numbers_a": [1],
                                "source_numbers_b": [3],
                            }
                        ],
                        "similarities": [
                            {
                                "point": "Shared benchmark",
                                "details": "Both evaluate retrieval on MS MARCO.",
                                "category": "dataset",
                                "significance": "Enables direct recall vs latency comparison.",
                                "source_numbers_a": [2],
                                "source_numbers_b": [3],
                                "source_numbers": [2, 3],
                            }
                        ],
                        "differences": [
                            {
                                "point": "Representation",
                                "details": "Doc A uses 384-d embeddings while Doc B uses exact lexical frequencies.",
                                "category": "methodology",
                                "significance": "Trades latency for semantic recall.",
                                "source_numbers_a": [1],
                                "source_numbers_b": [3],
                                "source_numbers": [1, 3],
                            }
                        ],
                        "methodology_comparison": [],
                        "results_metrics_comparison": [],
                        "conflicting_information": [
                            {
                                "point": "Latency vs Recall trade-off",
                                "details": "Doc A reports higher latency for higher recall; Doc B prioritizes sub-10ms latency.",
                                "category": "contradiction",
                                "significance": "Affects production SLA choice.",
                                "source_numbers_a": [2],
                                "source_numbers_b": [3],
                                "source_numbers": [2, 3],
                            }
                        ],
                        "missing_information": {
                            "missing_in_first": ["Sub-10ms latency measurements"],
                            "missing_in_second": ["Dense vector dimension details"],
                            "research_gaps": ["No hybrid RRF evaluation included"],
                        },
                        "strengths_and_weaknesses": {
                            "document_a_strengths": ["Higher recall@10"],
                            "document_a_weaknesses": ["Higher latency"],
                            "document_b_strengths": ["Sub-10ms latency"],
                            "document_b_weaknesses": ["No semantic recall reported"],
                        },
                        "important_observations": ["Hybrid retrieval combines both strengths."],
                        "final_summary": "Dense retrieval maximizes recall while BM25 minimizes latency.",
                        "cited_sources": [1, 2, 3],
                    }
                ),
                "meta-llama/llama-3.1-8b-instruct",
            )

        if "multiple-choice questions" in prompt:
            return (
                json.dumps(
                    {
                        "questions": [
                            {
                                "question": "What vector dimension does MiniLM use in Doc A?",
                                "options": ["128", "384", "768", "1024"],
                                "correct_index": 1,
                                "explanation": "Source 1 states MiniLM encodes queries into 384-dimensional vectors.",
                                "source_number": 1,
                            },
                            {
                                "question": "What benchmark is used in both studies?",
                                "options": ["ImageNet", "MS MARCO", "CIFAR-10", "MNIST"],
                                "correct_index": 1,
                                "explanation": "Source 2 reports experiments on MS MARCO.",
                                "source_number": 2,
                            },
                        ]
                    }
                ),
                "meta-llama/llama-3.1-8b-instruct",
            )

        if "flashcards" in prompt:
            return (
                json.dumps(
                    {
                        "flashcards": [
                            {
                                "front": "How many dimensions do MiniLM embeddings have?",
                                "back": "384 dimensions.",
                                "topic": "Embeddings",
                                "source_number": 1,
                            }
                        ]
                    }
                ),
                "meta-llama/llama-3.1-8b-instruct",
            )

        if "executive_overview" in prompt:
            return (
                json.dumps(
                    {
                        "executive_overview": "Cross-document synthesis of dense vs sparse retrieval on MS MARCO.",
                        "key_findings": [
                            {
                                "finding": "Dense retrieval improves recall@10 by 14% over lexical baselines.",
                                "source_number": 2,
                            }
                        ],
                        "important_concepts": ["Dense Retrieval", "BM25", "Recall@10"],
                        "named_entities": {
                            "authors": [],
                            "models_or_algorithms": ["MiniLM", "BM25"],
                            "datasets": ["MS MARCO"],
                            "organizations_or_tools": [],
                        },
                        "main_arguments": ["Dense embeddings capture semantic similarity."],
                        "methodologies": ["Benchmark evaluation on MS MARCO"],
                        "results_and_conclusions": ["BM25 achieves sub-10ms latency; MiniLM improves recall."],
                        "supported_research_gaps": ["Latency overhead in dense retrieval"],
                        "concept_relationships": [
                            {
                                "source_concept": "MiniLM",
                                "relationship": "improves",
                                "target_concept": "Recall@10",
                                "evidence": "14% higher recall@10 on MS MARCO",
                                "source_numbers": [2],
                            }
                        ],
                        "common_themes": ["Retrieval Effectiveness vs Latency"],
                        "cited_sources": [1, 2, 3],
                    }
                ),
                "meta-llama/llama-3.1-8b-instruct",
            )

        raise AssertionError(f"Unexpected prompt: {prompt[:120]}")

    monkeypatch.setattr(llm_service, "generate_chat_completion", fake_llm)

    active_user = {"current": user_a}
    app = create_app(Settings(DATABASE_URL=db_url, OPENROUTER_API_KEY="test-key"))
    app.dependency_overrides[get_current_user] = lambda: active_user["current"]
    client = TestClient(app)

    # 1. Compare two documents (rejects identical doc IDs with 422)
    assert client.post("/api/v1/documents/compare", json={"document_ids": [str(doc1_id), str(doc1_id)]}).status_code == 422

    comp_resp = client.post(
        "/api/v1/documents/compare",
        json={"document_ids": [str(doc1_id), str(doc2_id)], "focus": "latency and recall"},
    )
    assert comp_resp.status_code == 201
    comp = comp_resp.json()
    assert len(comp["similarities"]) == 1
    assert len(comp["differences"]) == 1
    assert len(comp["conflicting_information"]) == 1
    assert len(comp["missing_information"]["missing_in_first"]) == 1
    assert len(comp["citations"]) == 3

    # 2. Study Mode: generate MCQ quiz, grade answers, and generate/update flashcards
    quiz_resp = client.post(
        "/api/v1/study/generate",
        json={
            "document_ids": [str(doc1_id), str(doc2_id)],
            "material_type": "quiz",
            "difficulty": "medium",
            "count": 2,
        },
    )
    assert quiz_resp.status_code == 201
    quiz = quiz_resp.json()
    assert len(quiz["mcqs"]) == 2
    assert quiz["mcqs"][0]["page_number"] == 1
    assert quiz["mcqs"][0]["source_document"] == "dense_retrieval.pdf"

    grade_resp = client.post(
        "/api/v1/study/grade",
        json={"material_id": quiz["id"], "answers": {"q_1": 1, "q_2": 0}},
    )
    assert grade_resp.status_code == 200
    graded = grade_resp.json()
    assert graded["total_questions"] == 2
    assert graded["correct_count"] == 1
    assert graded["score_percentage"] == 50.0
    assert graded["results"][0]["is_correct"] is True
    assert graded["results"][1]["is_correct"] is False

    fc_resp = client.post(
        "/api/v1/study/generate",
        json={"document_ids": [str(doc1_id)], "material_type": "flashcard", "difficulty": "easy", "count": 1},
    )
    assert fc_resp.status_code == 201
    fc_id = fc_resp.json()["id"]
    fc_patch = client.patch(
        f"/api/v1/study/materials/{fc_id}/flashcards",
        json={"statuses": {"fc_1": "known"}},
    )
    assert fc_patch.status_code == 200
    assert fc_patch.json()["flashcards"][0]["status"] == "known"

    # 3. Research Intelligence analysis
    res_resp = client.post(
        "/api/v1/research/analyze",
        json={"document_ids": [str(doc1_id), str(doc2_id)]},
    )
    assert res_resp.status_code == 201
    report = res_resp.json()
    assert len(report["key_findings"]) == 1
    assert report["key_findings"][0]["document_id"] == str(doc1_id)
    assert report["key_findings"][0]["page_number"] == 3
    assert "MS MARCO" in report["named_entities"]["datasets"]
    assert len(report["citations"]) == 3

    # 4. Cross-user isolation across comparison, study, and research
    active_user["current"] = user_b
    assert client.post("/api/v1/documents/compare", json={"document_ids": [str(doc1_id), str(doc2_id)]}).status_code == 404
    assert client.post("/api/v1/study/grade", json={"material_id": quiz["id"], "answers": {"q_1": 1}}).status_code == 404
    assert client.delete(f"/api/v1/research/reports/{report['id']}").status_code == 404
    assert client.get("/api/v1/research/reports").json() == []
    assert client.get("/api/v1/study/materials").json() == []

    engine.dispose()
    dispose_engines()


def test_live_supabase_phase5_summary_study_and_research_on_processed_doc() -> None:
    """Verify real Phase 5 Summarize, Study MCQ + Grade, and Research Intelligence against live Supabase + OpenRouter."""
    from sqlalchemy import text
    from sqlalchemy.orm import Session
    from app.schemas.intelligence import StudyGenerateRequest, StudyGradeRequest

    settings = Settings()
    if not settings.is_database_configured or not settings.is_llm_configured:
        pytest.skip("Live DATABASE_URL or LLM provider credentials not configured.")

    engine = get_engine(settings)
    created_ids: list[UUID] = []
    try:
        with Session(bind=engine) as db:
            row = db.execute(
                text(
                    "SELECT d.id, d.user_id, d.original_filename "
                    "FROM public.documents d "
                    "JOIN public.document_chunks dc ON dc.document_id = d.id "
                    "WHERE d.processing_status IN ('completed', 'processed') "
                    "GROUP BY d.id, d.user_id, d.original_filename "
                    "LIMIT 1"
                )
            ).fetchone()
            if row is None:
                pytest.skip("No processed document found in live Supabase.")

            doc_id, user_id, filename = row
            user = AuthenticatedUser(id=user_id, email=None, role="authenticated")

            # 1. Live short summary persisted in study_materials
            summary = summarization_service.summarize_documents(
                db=db,
                user=user,
                document_ids=[doc_id],
                summary_type="short",
                settings=settings,
            )
            created_ids.append(summary.id)
            assert summary.overview.strip()
            assert len(summary.citations) >= 1
            assert all(c.filename == filename for c in summary.citations)

            # 2. Live Study MCQ generation + grading
            study_mat = study_service.generate_study_material(
                db=db,
                user=user,
                payload=StudyGenerateRequest(
                    document_ids=[doc_id],
                    material_type="mcq",
                    difficulty="medium",
                    count=2,
                ),
                settings=settings,
            )
            created_ids.append(study_mat.id)
            assert len(study_mat.mcqs) >= 1
            graded = study_service.grade_study_quiz(
                db=db,
                user=user,
                payload=StudyGradeRequest(
                    material_id=study_mat.id,
                    answers={study_mat.mcqs[0].id: study_mat.mcqs[0].correct_index},
                ),
            )
            assert graded.correct_count >= 1

            # 3. Live Research Intelligence report
            report = research_service.analyze_documents(
                db=db,
                user=user,
                document_ids=[doc_id],
                settings=settings,
            )
            created_ids.append(report.id)
            assert report.executive_overview.strip()
            assert len(report.citations) >= 1
    finally:
        if created_ids:
            with Session(bind=engine) as cleanup_db:
                for mid in created_ids:
                    rec = cleanup_db.get(StudyMaterial, mid)
                    if rec is not None:
                        cleanup_db.delete(rec)
                cleanup_db.commit()
        dispose_engines()
