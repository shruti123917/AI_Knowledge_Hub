"""Phase 11 Step 6 tests for Research Intelligence epistemic separation, contradictions, strict citations, coverage, and legacy compat."""

import json
from pathlib import Path
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.models.entities import Base, Document, DocumentChunk, StudyMaterial
from app.services import llm_service, research_service
from app.utils.auth import AuthenticatedUser


def test_research_intelligence_separation_contradictions_strict_citations_and_coverage(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "phase11_research.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    user = AuthenticatedUser(id=uuid4(), email="r@example.com", role="authenticated")

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as db:
        doc_a = Document(user_id=user.id, title="Dense Retrieval Paper", original_filename="dense.pdf", file_type="pdf", processing_status="completed", total_pages=6)
        doc_b = Document(user_id=user.id, title="Lexical Baseline Study", original_filename="bm25.pdf", file_type="pdf", processing_status="completed", total_pages=5)
        db.add_all([doc_a, doc_b])
        db.flush()

        filler = "Experimental evaluation notes covering ablation methodology, dataset splits, and benchmark protocols. " * 6
        db.add_all(
            [
                DocumentChunk(document_id=doc_a.id, user_id=user.id, chunk_index=0, page_number=1, content=f"# Abstract\nEvaluates 384-d MiniLM dense retrieval on MS MARCO. {filler}", embedding=[0.1] * 384),
                DocumentChunk(document_id=doc_a.id, user_id=user.id, chunk_index=1, page_number=6, content=f"## Results\nMiniLM achieves 91.4% Recall@10 (+14%) with 22ms p95 latency; outperforms BM25 on accuracy. {filler}", embedding=[0.2] * 384),
                DocumentChunk(document_id=doc_b.id, user_id=user.id, chunk_index=0, page_number=1, content=f"# Abstract\nEvaluates BM25 sparse retrieval on MS MARCO. {filler}", embedding=[0.3] * 384),
                DocumentChunk(document_id=doc_b.id, user_id=user.id, chunk_index=1, page_number=5, content=f"## Results\nBM25 achieves 9ms latency and claims sparse retrieval outperforms dense retrieval on accuracy. {filler}", embedding=[0.4] * 384),
            ]
        )
        db.commit()

        captured = []

        def fake_research_llm(messages, settings, http_client=None, temperature=None, max_tokens=None):
            prompt = messages[-1]["content"]
            captured.append({"prompt": prompt, "temp": temperature, "max_tokens": max_tokens})
            if "Extract ALL important grounded evidence" in prompt:
                return (
                    json.dumps(
                        {
                            "findings": [{"finding": "91.4% Recall@10 at 22ms", "source_number": 2}],
                            "inferences": [{"finding": "Hybrid fusion could combine latency and recall", "source_number": 2}],
                            "concepts": ["Dense Retrieval", "BM25"],
                            "entities": {"authors": [], "models_or_algorithms": ["MiniLM", "BM25"], "datasets": ["MS MARCO"], "organizations_or_tools": []},
                            "arguments": ["Dense captures semantics"],
                            "methodologies": ["MS MARCO benchmark evaluation"],
                            "results_and_conclusions": ["91.4% Recall@10 vs 9ms BM25"],
                            "contradictions": [{"point": "Accuracy winner", "details": "Conflicting accuracy claims", "source_numbers": [2, 4]}],
                            "relationships": [{"source_concept": "MiniLM", "relationship": "outperforms", "target_concept": "BM25", "evidence": "+14% recall", "source_numbers": [2]}],
                            "explicit_gaps": ["Missing memory profiling"],
                            "unanswered_questions": ["How does quantization affect recall?"],
                            "cited_sources": [1, 2],
                        }
                    ),
                    "mock-model",
                )
            return (
                json.dumps(
                    {
                        "document_type": "research_paper",
                        "executive_overview": "Cross-document synthesis of dense MiniLM vs BM25 on MS MARCO [Source 2] [Source 4].",
                        "key_findings": [
                            {"finding": "MiniLM evaluates 384-d vectors on MS MARCO.", "evidence_type": "direct_finding", "confidence": "high", "source_number": 1},
                            {"finding": "BM25 achieves 9ms latency and claims sparse beats dense.", "evidence_type": "direct_finding", "confidence": "high", "source_number": 2},
                            {"finding": "Unverified bogus metric claim.", "evidence_type": "direct_finding", "confidence": "low", "source_number": 99},  # MUST be flagged unverified!
                        ],
                        "inferences": [
                            {"finding": "Combining dense recall with BM25 lexical precision likely improves robustness.", "evidence_type": "inference", "confidence": "medium", "source_number": 1},
                        ],
                        "important_concepts": ["Dense Retrieval", "BM25", "Recall@10"],
                        "named_entities": {"authors": [], "models_or_algorithms": ["MiniLM", "BM25"], "datasets": ["MS MARCO"], "organizations_or_tools": []},
                        "main_arguments": ["Semantic vectors vs exact lexical match"],
                        "methodologies": ["MS MARCO retrieval benchmark"],
                        "results_and_conclusions": ["MiniLM: 91.4% Recall@10, 22ms; BM25: 9ms"],
                        "contradictions": [
                            {"point": "Accuracy superiority", "details": "Doc A reports dense outperforms BM25; Doc B claims sparse outperforms dense.", "source_numbers": [1, 2]},
                            {"point": "One-sided conflict", "details": "Cites only one source.", "source_numbers": [1]},  # MUST be dropped!
                        ],
                        "supported_research_gaps": ["Missing memory profiling"],
                        "unanswered_questions": ["How does quantization affect recall?"],
                        "research_opportunities": ["Benchmark quantized hybrid RRF under 500 QPS."],
                        "concept_relationships": [
                            {"source_concept": "MiniLM", "relationship": "achieves", "target_concept": "91.4% Recall@10", "evidence": "Results", "source_numbers": [1, 99]},
                        ],
                        "common_themes": ["Latency vs Recall Trade-offs"],
                        "cited_sources": [1, 2, 88],
                    }
                ),
                "mock-model",
            )

        monkeypatch.setattr(llm_service, "generate_chat_completion", fake_research_llm)

        # Force hierarchical multi-batch mode with tight max_batches to test partial coverage + no 5-item cap!
        settings = Settings(
            _env_file=None,
            DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
            OPENROUTER_API_KEY="k",
            PHASE5_BATCH_MAX_CHARS=1200,
            PHASE5_MAX_BATCHES_PER_DOC=2,
        )
        report = research_service.analyze_documents(db, user, [doc_a.id, doc_b.id], settings=settings, focus="accuracy vs latency")
        assert report.document_types == ["research_paper", "research_paper"]
        assert "max 5 items" not in captured[0]["prompt"].lower()
        assert "no arbitrary 5-item cap" in captured[-1]["prompt"].lower()
        assert captured[-1]["max_tokens"] == 3000

        # Direct findings vs inferences vs opportunities separated cleanly
        assert len(report.key_findings) == 3
        assert report.key_findings[0].source_number == 1 and report.key_findings[0].is_source_verified is True
        assert report.key_findings[2].is_source_verified is False  # Bogus 99 NOT defaulted to Source 1!
        assert report.key_findings[2].source_number is None
        assert report.key_findings[2].page_number is None
        assert len(report.inferences) == 1 and report.inferences[0].evidence_type == "inference"
        assert report.research_opportunities == ["Benchmark quantized hybrid RRF under 500 QPS."]
        assert report.unanswered_questions == ["How does quantization affect recall?"]

        # Contradictions require >=2 valid sources
        assert len(report.contradictions) == 1
        assert report.contradictions[0].source_numbers == [1, 2]
        assert any("Dropped unverified contradiction" in w for w in report.validation_warnings)

        # Concept relationship preserves valid source_number [1] and strips bogus 99
        assert report.concept_relationships[0].source_numbers == [1]
        assert report.rejected_citations_count >= 3  # 99 in finding + 99 in rel + 88 in cited_sources

        # Partial coverage disclosed honestly
        assert report.coverage is not None and report.coverage.is_partial is True
        assert report.coverage.total_chunks == 4
        assert any("Partial document coverage" in w for w in report.validation_warnings)

        # Legacy persisted research report deserializes cleanly
        db.add(
            StudyMaterial(
                user_id=user.id,
                document_id=doc_a.id,
                material_type="research_report",
                payload={
                    "document_ids": [str(doc_a.id)],
                    "document_titles": [doc_a.title],
                    "executive_overview": "Legacy overview",
                    "key_findings": [{"finding": "Old finding", "document_id": str(doc_a.id), "filename": "dense.pdf", "document_title": doc_a.title, "page_number": 1, "excerpt": "Old excerpt"}],
                    "important_concepts": [],
                    "named_entities": {},
                    "main_arguments": [],
                    "methodologies": [],
                    "results_and_conclusions": [],
                    "supported_research_gaps": [],
                    "concept_relationships": [],
                    "common_themes": [],
                    "citations": [],
                    "model_used": "old-model",
                },
            )
        )
        db.commit()
        reports = research_service.list_research_reports(db, user)
        assert len(reports) == 2

    engine.dispose()
