"""Phase 11 Step 3 tests for doc-type-aware Summarizer, hierarchical preservation, coverage, and strict citations."""

import json
from pathlib import Path
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.models.entities import Base, Document, DocumentChunk, StudyMaterial
from app.services import llm_service, summarization_service
from app.utils.auth import AuthenticatedUser


def _seed_long_research_paper(db, user_id):
    doc = Document(
        user_id=user_id,
        title="Hybrid Retrieval Benchmark Paper",
        original_filename="hybrid_bench.pdf",
        file_type="pdf",
        processing_status="completed",
        total_pages=8,
    )
    db.add(doc)
    db.flush()
    filler = "Detailed evaluation protocol notes and retrieval indexing commentary across distributed nodes. " * 6
    chunks = [
        (0, 1, f"# Abstract\nWe propose a hybrid RRF methodology evaluated on the MS MARCO dataset with baseline ablation. {filler}"),
        (1, 2, f"## 2. Architecture\nDual-encoder 384-d MiniLM combined with PostgreSQL tsvector BM25 scoring. {filler}"),
        (2, 3, f"## 3. Dataset Setup\nUses 8.8M passages with 6,980 dev queries and strict latency tracking. {filler}"),
        (3, 4, f"## 4. Implementation\nBatch size 32, cosine threshold 0.25, RRF constant k=60. {filler}"),
        (4, 5, f"## 5. Experiments\nEvaluated single-node CPU and pooled PostgreSQL connections. {filler}"),
        (5, 6, f"## 6. Quantitative Results\n| Model | Recall@10 | p95 Latency |\n| Hybrid | 94.2% | 22ms |\nOutperforms BM25 by 14.3% (p < 0.01). {filler}"),
        (6, 7, f"## 7. Limitations & Assumptions\nAssumes normalized embeddings; memory reaches 4.8 GB at 1M vectors. {filler}"),
        (7, 8, f"## 8. Conclusion\nHybrid retrieval is optimal when recall matters alongside sub-50ms latency. {filler}"),
    ]
    for idx, page, content in chunks:
        db.add(
            DocumentChunk(
                document_id=doc.id,
                user_id=user_id,
                chunk_index=idx,
                page_number=page,
                content=content,
                embedding=[0.1] * 384,
            )
        )
    db.commit()
    return doc


def test_summarizer_modes_doc_type_preservation_and_honest_coverage(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "phase11_summ.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    user = AuthenticatedUser(id=uuid4(), email="s@example.com", role="authenticated")

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as db:
        doc = _seed_long_research_paper(db, user.id)
        doc_id = doc.id

        recorded_calls: list[dict] = []

        def fake_llm(messages, settings, http_client=None, temperature=None, max_tokens=None):
            prompt = messages[-1]["content"]
            recorded_calls.append({"prompt": prompt, "temp": temperature, "max_tokens": max_tokens})
            if "Extract a faithful structured digest" in prompt:
                return (
                    json.dumps(
                        {
                            "section_title": "Evaluation & Results",
                            "page_range": "",
                            "section_headings": [],
                            "summary": "Covers metrics and limitations.",
                            "methodology_and_details": ["RRF k=60 with 384-d MiniLM"],
                            "metrics_and_results": ["94.2% Recall@10, 22ms p95 latency"],
                            "key_points": ["14.3% gain over BM25"],
                            "findings": ["Assumes normalized embeddings"],
                            "examples": ["8.8M passage MS MARCO corpus"],
                            "limitations": ["4.8 GB memory at 1M vectors"],
                            "assumptions": ["Normalized vectors"],
                            "terminology": [{"term": "RRF", "definition": "Reciprocal Rank Fusion"}],
                            "cited_sources": [1],
                        }
                    ),
                    "mock-model",
                )
            return (
                json.dumps(
                    {
                        "document_type": "research_paper",
                        "overview": "Hybrid RRF improves Recall@10 to 94.2% at 22ms p95 latency [Source 1].",
                        "background": "Addresses trade-off between lexical precision and dense recall.",
                        "main_topics": ["Hybrid Retrieval", "RRF", "MS MARCO"],
                        "methodology_and_details": ["Dual-encoder 384-d MiniLM + BM25, RRF k=60 [Source 1]"],
                        "section_summaries": [
                            {
                                "section_title": "Results & Limitations",
                                "section_heading": "6. Quantitative Results",
                                "page_range": "pp. 6-7",
                                "summary": "94.2% Recall@10 at 22ms; 4.8 GB RAM at 1M vectors [Source 1] [Source 99]",
                                "source_numbers": [1, 99],  # 99 MUST be rejected!
                            }
                        ],
                        "important_points": ["14.3% improvement over BM25 (p < 0.01)"],
                        "key_terminology": [{"term": "RRF", "definition": "Rank fusion method"}],
                        "important_findings": ["94.2% Recall@10 [Source 1]"],
                        "examples": ["8.8M MS MARCO passages"],
                        "limitations": ["Memory reaches 4.8 GB at 1M vectors [Source 1]"],
                        "assumptions": ["Embeddings are L2-normalized"],
                        "key_takeaways": ["Hybrid retrieval balances recall and latency."],
                        "conclusions": ["Recommended for sub-50ms enterprise QA."],
                        "cited_sources": [1, 99],
                    }
                ),
                "mock-model",
            )

        monkeypatch.setattr(llm_service, "generate_chat_completion", fake_llm)

        # 1. Short mode with tight batch cap -> balanced selection + honest partial coverage
        short_settings = Settings(
            _env_file=None,
            DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
            OPENROUTER_API_KEY="k",
            PHASE5_BATCH_MAX_CHARS=2600,
        )
        short_resp = summarization_service.summarize_documents(db, user, [doc_id], "short", short_settings)
        assert short_resp.document_types == ["research_paper"]
        assert "RESEARCH PAPER" in recorded_calls[0]["prompt"]
        assert "SHORT SUMMARY" in recorded_calls[0]["prompt"]
        assert recorded_calls[0]["max_tokens"] == 1200
        assert short_resp.coverage is not None
        assert short_resp.coverage.is_partial is True
        assert short_resp.coverage.total_chunks == 8
        assert len(short_resp.coverage.omitted_pages) > 0
        assert any("Partial document coverage" in w for w in short_resp.validation_warnings)
        # Invalid [Source 99] MUST be stripped and counted!
        assert short_resp.rejected_citations_count >= 2
        assert all(c.source_number != 99 for c in short_resp.citations)
        assert short_resp.section_summaries[0].source_numbers == [1]

        # 2. Detailed mode forcing map-reduce WITH omitted interior batches -> preserves headings/page ranges & discloses omission
        recorded_calls.clear()
        hier_settings = Settings(
            _env_file=None,
            DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
            OPENROUTER_API_KEY="k",
            PHASE5_BATCH_MAX_CHARS=1500,
            PHASE5_MAX_BATCHES_PER_DOC=2,
        )
        det_resp = summarization_service.summarize_documents(db, user, [doc_id], "detailed", hier_settings)
        assert det_resp.hierarchical_batches_used == 2
        assert det_resp.coverage is not None and det_resp.coverage.is_partial is True
        assert det_resp.coverage.omitted_chunk_count > 0
        reduce_prompt = recorded_calls[-1]["prompt"]
        assert "DETAILED SUMMARY" in reduce_prompt
        assert "94.2% Recall@10" in reduce_prompt
        assert "4.8 GB memory at 1M vectors" in reduce_prompt
        assert "Headings:" in reduce_prompt
        assert recorded_calls[-1]["max_tokens"] == 2600
        assert det_resp.limitations == ["Memory reaches 4.8 GB at 1M vectors [Source 1]"]
        assert det_resp.assumptions == ["Embeddings are L2-normalized"]

        # 3. Section-wise mode uses higher token budget (2800) and chronological instruction
        recorded_calls.clear()
        full_settings = Settings(
            _env_file=None,
            DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
            OPENROUTER_API_KEY="k",
            PHASE5_BATCH_MAX_CHARS=20000,
        )
        sec_resp = summarization_service.summarize_documents(db, user, [doc_id], "section_wise", full_settings)
        assert "SECTION-WISE SUMMARY" in recorded_calls[0]["prompt"]
        assert recorded_calls[0]["max_tokens"] == 2800
        assert sec_resp.coverage is not None and sec_resp.coverage.is_partial is False
        assert sec_resp.coverage.coverage_pct == 100.0
        assert sec_resp.section_summaries[0].page_range == "pp. 6-7"

        # 4. Zero-silent-fallback check when model emits ONLY invalid source numbers
        def bad_cit_llm(messages, settings, http_client=None, temperature=None, max_tokens=None):
            return (
                json.dumps(
                    {
                        "overview": "Overview without valid sources.",
                        "cited_sources": [999],
                    }
                ),
                "mock-model",
            )

        monkeypatch.setattr(llm_service, "generate_chat_completion", bad_cit_llm)
        bad_resp = summarization_service.summarize_documents(db, user, [doc_id], "short", full_settings)
        assert bad_resp.citations == []
        assert bad_resp.rejected_citations_count >= 1
        assert any("No verifiable source citations" in w for w in bad_resp.validation_warnings)

        # 5. Legacy persisted summary deserializes cleanly
        db.add(
            StudyMaterial(
                user_id=user.id,
                document_id=doc_id,
                material_type="summary",
                payload={
                    "summary_type": "short",
                    "document_ids": [str(doc_id)],
                    "document_titles": [doc.title],
                    "overview": "Legacy summary",
                    "main_topics": [],
                    "section_summaries": [],
                    "important_points": [],
                    "key_terminology": [],
                    "important_findings": [],
                    "key_takeaways": [],
                    "conclusions": [],
                    "citations": [],
                    "hierarchical_batches_used": 1,
                    "model_used": "legacy-model",
                },
            )
        )
        db.commit()
        summaries = summarization_service.list_summaries(db, user)
        assert len(summaries) == 5

    engine.dispose()


def test_summarizer_technical_doc_type_detection(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "phase11_summ_tech.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    user = AuthenticatedUser(id=uuid4(), email="t@example.com", role="authenticated")

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as db:
        doc = Document(
            user_id=user.id,
            title="FastAPI Deployment Guide",
            original_filename="deploy_guide.md",
            file_type="txt",
            processing_status="completed",
            total_pages=1,
        )
        db.add(doc)
        db.flush()
        db.add(
            DocumentChunk(
                document_id=doc.id,
                user_id=user.id,
                chunk_index=0,
                page_number=1,
                content="## Architecture\nDocker and Kubernetes deployment with PostgreSQL schema, API endpoint authentication, and security configuration.",
                embedding=[0.1] * 384,
            )
        )
        db.commit()

        seen = {}

        def fake_llm(messages, settings, http_client=None, temperature=None, max_tokens=None):
            seen["prompt"] = messages[-1]["content"]
            return (
                json.dumps({"document_type": "technical_doc", "overview": "Tech guide [Source 1].", "cited_sources": [1]}),
                "mock-model",
            )

        monkeypatch.setattr(llm_service, "generate_chat_completion", fake_llm)
        resp = summarization_service.summarize_documents(
            db, user, [doc.id], "detailed", Settings(_env_file=None, DATABASE_URL=f"sqlite:///{db_path.as_posix()}", OPENROUTER_API_KEY="k")
        )
        assert resp.document_types == ["technical_doc"]
        assert "TECHNICAL DOCUMENTATION" in seen["prompt"]

    engine.dispose()
