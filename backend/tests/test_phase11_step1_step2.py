"""Phase 11 tests for Shared Evidence/Context Layer, LLM JSON repair/presets, and 2-Stage Document Comparison."""

import json
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.models.entities import Base, Document, DocumentChunk, StudyMaterial
from app.services import comparison_service, document_context_service, llm_service, retrieval_service
from app.services.retrieval_service import RetrievedChunk
from app.utils.auth import AuthenticatedUser


def _make_chunk(
    doc_id,
    idx: int,
    page: int,
    content: str,
    title: str = "Paper",
    filename: str = "paper.pdf",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid4(),
        document_id=doc_id,
        document_title=title,
        filename=filename,
        chunk_index=idx,
        page_number=page,
        content=content,
        matched_by=["document"],
    )


def test_detect_doc_type_sections_and_signal_scoring() -> None:
    doc_id = uuid4()
    research_chunks = [
        _make_chunk(
            doc_id,
            0,
            1,
            "# Abstract\nWe propose a novel methodology evaluated on the MS MARCO dataset with baseline ablation.",
        ),
        _make_chunk(
            doc_id,
            1,
            4,
            "3.2 Evaluation Results\n| Model | Recall@10 | Latency |\n| MiniLM | 94.2% | 18ms |\nCompared to BM25, recall improves significantly (p < 0.01).",
        ),
        _make_chunk(
            doc_id,
            2,
            8,
            "References\n[1] Smith et al. 2020. [2] Jones et al. 2021.",
        ),
    ]
    assert document_context_service.detect_document_type(research_chunks, "Dense Paper", "dense.pdf") == "research_paper"
    markers = document_context_service.detect_section_markers(research_chunks)
    headings = [m["heading"] for m in markers]
    assert "Abstract" in headings
    assert "3.2 Evaluation Results" in headings

    sig_results = document_context_service.score_chunk_signal(research_chunks[1])
    sig_refs = document_context_service.score_chunk_signal(research_chunks[2])
    assert sig_results > sig_refs + 4.0

    tech_chunks = [
        _make_chunk(
            uuid4(),
            0,
            1,
            "## System Architecture\nFastAPI backend deployment using Docker and Kubernetes with PostgreSQL schema migrations and API endpoint authentication.",
        )
    ]
    assert document_context_service.detect_document_type(tech_chunks, "Service Guide", "ops.md") == "technical_doc"

    general_chunks = [
        _make_chunk(uuid4(), 0, 1, "Annual meeting minutes covering budget priorities, team schedules, and office relocation plans.")
    ]
    assert document_context_service.detect_document_type(general_chunks, "Notes", "notes.txt") == "general"


def test_balanced_selection_captures_late_metrics_and_reports_honest_coverage(tmp_path: Path) -> None:
    """Before/after proof: old sequential fill skips late-document metrics; new balanced selector captures them."""
    db_path = tmp_path / "balanced_sel.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    user = AuthenticatedUser(id=uuid4(), email="eval@example.com", role="authenticated")

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as db:
        doc = Document(
            user_id=user.id,
            title="Long Retrieval Evaluation",
            original_filename="long_eval.pdf",
            file_type="pdf",
            processing_status="completed",
            total_pages=10,
        )
        db.add(doc)
        db.flush()

        # 10 equal-length substantial chunks (~620 chars each). Critical results sit in chunk 6 (p.7) and limitations in chunk 8 (p.9).
        filler = "Background commentary on general information retrieval workflows and historical indexing strategies. " * 6
        contents = [
            f"# Abstract\nOverview of hybrid retrieval architecture evaluated across enterprise corpora. {filler}"[:620],
            f"Background A\n{filler}"[:620],
            f"Background B\n{filler}"[:620],
            f"Background C\n{filler}"[:620],
            f"Background D\n{filler}"[:620],
            f"Background E\n{filler}"[:620],
            ("## 4. Quantitative Results\n| System | F1 | Recall@10 | Latency |\n| Hybrid-RRF | 94.2% | 0.91 | 22ms |\nOutperforms baseline by 18.4% (p < 0.005). " + filler)[:620],
            f"Additional qualitative discussion on user studies. {filler}"[:620],
            ("## 5. Limitations\nMemory footprint reaches 4.8 GB at 1M vectors; latency degrades above 500 QPS without quantization. " + filler)[:620],
            ("## 6. Conclusion\nHybrid retrieval is preferred for high-recall enterprise QA when sub-50ms SLA is acceptable. " + filler)[:620],
        ]
        for idx, text_body in enumerate(contents):
            db.add(
                DocumentChunk(
                    document_id=doc.id,
                    user_id=user.id,
                    chunk_index=idx,
                    page_number=idx + 1,
                    content=text_body,
                    embedding=[0.05] * 384,
                )
            )
        db.commit()

        all_chunks = document_context_service.load_ordered_chunks_for_documents(db, user, [doc])

        # Legacy sequential-fill budget (same ~3,000 char window)
        legacy_selected = []
        used = 0
        for candidate in [all_chunks[0], all_chunks[-1], all_chunks[len(all_chunks) // 2], *all_chunks[1:-1]]:
            cost = len(candidate.content) + 120
            if legacy_selected and used + cost > 3000:
                continue
            if candidate.chunk_id not in {c.chunk_id for c in legacy_selected}:
                legacy_selected.append(candidate)
                used += cost
        legacy_indices = {c.chunk_index for c in legacy_selected}

        # New Phase 11 balanced signal-aware selection
        new_selected, coverage = document_context_service.select_balanced_chunks(
            db=db,
            user=user,
            doc=doc,
            query=None,
            max_chars=3000,
            settings=None,
            all_chunks=all_chunks,
        )
        new_indices = {c.chunk_index for c in new_selected}

        assert 6 not in legacy_indices  # Legacy sequential fill missed p.7 quantitative results!
        assert 8 not in legacy_indices  # Legacy sequential fill missed p.9 limitations!
        assert 6 in new_indices  # New balanced selector captured p.7 table + metrics!
        assert 8 in new_indices  # New balanced selector captured p.9 limitations!
        assert 0 in new_indices and 9 in new_indices
        assert coverage["is_partial"] is True
        assert coverage["total_chunks"] == 10
        assert coverage["analyzed_chunks"] == len(new_selected)
        assert coverage["coverage_pct"] < 100.0
        assert len(coverage["omitted_pages"]) > 0

        # Batch partitioning coverage metadata check
        batches, batch_cov = document_context_service.partition_chunk_batches_with_coverage(
            all_chunks, documents=[doc], max_chars_per_batch=1500, max_batches=2
        )
        assert len(batches) == 2
        assert batch_cov["is_partial"] is True
        assert batch_cov["omitted_chunk_count"] > 0

    engine.dispose()


def test_strict_citation_validation_has_no_silent_fallback() -> None:
    doc_a_id = uuid4()
    doc_b_id = uuid4()
    chunk_a = _make_chunk(doc_a_id, 0, 1, "Doc A fact", title="Doc A", filename="a.pdf")
    chunk_b = _make_chunk(doc_b_id, 0, 2, "Doc B fact", title="Doc B", filename="b.pdf")
    _, source_map = document_context_service.format_sources_block([chunk_a, chunk_b], start_index=1)

    # Strict: reject nonexistent 99 and cross-doc source 2 when only doc_a allowed
    valid, rejected = document_context_service.validate_citations_strict(
        [1, 2, 99], source_map, allowed_document_ids={doc_a_id}
    )
    assert [c.source_number for c in valid] == [1]
    assert rejected == [2, 99]

    # No silent fallback on resolve_citations when source_numbers is empty or invalid
    assert document_context_service.resolve_citations([], source_map) == []
    assert document_context_service.resolve_citations([999], source_map) == []


def test_neighbor_expansion_and_diverse_hybrid_search(tmp_path: Path) -> None:
    db_path = tmp_path / "retrieval_helpers.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    user_a = AuthenticatedUser(id=uuid4(), email="a@example.com", role="authenticated")
    user_b = AuthenticatedUser(id=uuid4(), email="b@example.com", role="authenticated")

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as db:
        doc1 = Document(user_id=user_a.id, title="Doc 1", original_filename="d1.pdf", file_type="pdf", processing_status="completed")
        doc2 = Document(user_id=user_a.id, title="Doc 2", original_filename="d2.pdf", file_type="pdf", processing_status="completed")
        doc_other = Document(user_id=user_b.id, title="Secret", original_filename="secret.pdf", file_type="pdf", processing_status="completed")
        db.add_all([doc1, doc2, doc_other])
        db.flush()

        for i in range(4):
            db.add(
                DocumentChunk(
                    document_id=doc1.id,
                    user_id=user_a.id,
                    chunk_index=i,
                    page_number=i + 1,
                    content=f"Transformer latency benchmark step {i} with strong scores",
                    embedding=[1.0] + [0.0] * 383,
                )
            )
        db.add(
            DocumentChunk(
                document_id=doc2.id,
                user_id=user_a.id,
                chunk_index=0,
                page_number=1,
                content="Transformer latency benchmark alternative sparse approach",
                embedding=[0.95] + [0.0] * 383,
            )
        )
        db.add(
            DocumentChunk(
                document_id=doc_other.id,
                user_id=user_b.id,
                chunk_index=0,
                page_number=1,
                content="Transformer latency confidential user B record",
                embedding=[1.0] + [0.0] * 383,
            )
        )
        db.commit()

        seed_chunk = document_context_service.load_ordered_chunks_for_documents(db, user_a, [doc1])[1]
        expanded = retrieval_service.expand_with_neighbor_chunks(db, user_a, [seed_chunk], window=1, max_extra=2)
        assert [c.chunk_index for c in expanded] == [0, 1, 2]
        assert all(c.document_id == doc1.id for c in expanded)

        settings = Settings(_env_file=None, DATABASE_URL=f"sqlite:///{db_path.as_posix()}", OPENROUTER_API_KEY="k")

        class _DummyModel:
            def encode(self, texts, normalize_embeddings=True, **kwargs):
                import numpy as np
                return np.array([[1.0] + [0.0] * 383 for _ in texts])

        hits, stats = retrieval_service.hybrid_search_diverse(
            db=db,
            user=user_a,
            query="transformer latency benchmark",
            settings=settings,
            top_k=3,
            model_override=_DummyModel(),
        )
        hit_doc_ids = {c.document_id for c in hits}
        assert doc1.id in hit_doc_ids
        assert doc2.id in hit_doc_ids  # Doc 2 is NOT crowded out by Doc 1!
        assert doc_other.id not in hit_doc_ids  # Strict user isolation!
        assert stats["distinct_documents"] == 2

    engine.dispose()


def test_task_llm_presets_and_non_truncating_json_repair(monkeypatch) -> None:
    settings = Settings(_env_file=None, OPENROUTER_API_KEY="k")
    comp_temp, comp_tokens = llm_service.get_task_llm_params("comparison_synthesize", settings)
    extract_temp, _ = llm_service.get_task_llm_params("comparison_extract", settings)
    assert extract_temp < comp_temp
    assert comp_tokens >= 2400

    override_settings = Settings(_env_file=None, OPENROUTER_API_KEY="k", LLM_TEMPERATURE=0.33, LLM_MAX_TOKENS=1900)
    assert llm_service.get_task_llm_params("comparison_synthesize", override_settings) == (0.33, 1900)

    class _ItemSchema(BaseModel):
        items: list[str] = Field(min_length=6)

    captured_prompts: list[str] = []
    calls = {"n": 0}

    def fake_schema_err(messages, settings, http_client=None, temperature=None, max_tokens=None):
        calls["n"] += 1
        captured_prompts.append(messages[-1]["content"])
        if calls["n"] == 1:
            return json.dumps({"items": ["a", "b"]}), "mock-model"
        return json.dumps({"items": ["a", "b", "c", "d", "e", "f"]}), "mock-model"

    monkeypatch.setattr(llm_service, "generate_chat_completion", fake_schema_err)
    parsed, _ = llm_service.generate_structured_json([{"role": "user", "content": "list 6"}], _ItemSchema, settings)
    assert len(parsed.items) == 6
    # Repair prompt must NOT instruct the model to cap arrays to 5 items!
    assert "at most 5 items" not in captured_prompts[1].lower()
    assert "items" in captured_prompts[1]


def test_two_stage_comparison_strict_ownership_contradictions_and_legacy_compat(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "phase11_compare.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    user_a = AuthenticatedUser(id=uuid4(), email="alice@example.com", role="authenticated")
    user_b = AuthenticatedUser(id=uuid4(), email="bob@example.com", role="authenticated")
    settings = Settings(_env_file=None, DATABASE_URL=f"sqlite:///{db_path.as_posix()}", OPENROUTER_API_KEY="k")

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as db:
        doc_a = Document(
            user_id=user_a.id,
            title="GraphRAG Architecture Study",
            original_filename="graphrag.pdf",
            file_type="pdf",
            processing_status="completed",
            total_pages=5,
        )
        doc_b = Document(
            user_id=user_a.id,
            title="Flat Vector RAG Benchmark",
            original_filename="flat_rag.pdf",
            file_type="pdf",
            processing_status="completed",
            total_pages=4,
        )
        db.add_all([doc_a, doc_b])
        db.flush()

        db.add_all(
            [
                DocumentChunk(
                    document_id=doc_a.id,
                    user_id=user_a.id,
                    chunk_index=0,
                    page_number=1,
                    content="# Abstract\nGraphRAG builds entity knowledge graphs over datasets to improve multi-hop reasoning methodology.",
                    embedding=[0.1] * 384,
                ),
                DocumentChunk(
                    document_id=doc_a.id,
                    user_id=user_a.id,
                    chunk_index=1,
                    page_number=5,
                    content="## Results & Limitations\nOn HotpotQA multi-hop benchmarks, GraphRAG achieves 86.4% F1 (+12% vs baseline). Limitation: indexing cost is 3.5x higher; p95 latency is 820ms.",
                    embedding=[0.2] * 384,
                ),
                DocumentChunk(
                    document_id=doc_b.id,
                    user_id=user_a.id,
                    chunk_index=0,
                    page_number=1,
                    content="# Abstract\nFlat Vector RAG indexes 384-d embeddings with pgvector HNSW for low-latency enterprise QA experiments.",
                    embedding=[0.3] * 384,
                ),
                DocumentChunk(
                    document_id=doc_b.id,
                    user_id=user_a.id,
                    chunk_index=1,
                    page_number=4,
                    content="## Results\nOn HotpotQA benchmarks, Flat Vector RAG reports 74.1% F1 with p95 latency of 45ms and argues flat indexing always beats graph indexing on latency and accuracy.",
                    embedding=[0.4] * 384,
                ),
            ]
        )
        db.commit()

        stage_calls = []

        def fake_compare_llm(messages, settings, http_client=None, temperature=None, max_tokens=None):
            prompt = messages[-1]["content"]
            if "Target: Document A" in prompt:
                stage_calls.append("extract_a")
                return (
                    json.dumps(
                        {
                            "document_type": "research_paper",
                            "scope_summary": "Proposes GraphRAG entity graphs evaluated on HotpotQA.",
                            "fields": [
                                {"dimension": "Proposed methodology", "value": "Entity knowledge graph retrieval [Source 1]", "source_numbers": [1]},
                                {"dimension": "Quantitative results", "value": "86.4% F1, 820ms p95 latency [Source 2]", "source_numbers": [2]},
                                {"dimension": "Security considerations", "value": "Not found in the provided document.", "source_numbers": []},
                            ],
                            "key_metrics_and_results": ["86.4% F1 on HotpotQA [Source 2]", "820ms p95 latency [Source 2]"],
                            "strengths": ["Strong multi-hop F1 [Source 2]"],
                            "limitations": ["3.5x indexing cost [Source 2]"],
                            "unique_topics": ["Entity knowledge graphs"],
                            "cited_sources": [1, 2, 3],  # 3 belongs to Doc B — MUST be rejected!
                        }
                    ),
                    "mock-model",
                )
            if "Target: Document B" in prompt:
                stage_calls.append("extract_b")
                return (
                    json.dumps(
                        {
                            "document_type": "research_paper",
                            "scope_summary": "Evaluates flat pgvector HNSW retrieval on HotpotQA.",
                            "fields": [
                                {"dimension": "Proposed methodology", "value": "Flat 384-d pgvector HNSW [Source 3]", "source_numbers": [3]},
                                {"dimension": "Quantitative results", "value": "74.1% F1, 45ms p95 latency [Source 4]", "source_numbers": [4]},
                            ],
                            "key_metrics_and_results": ["74.1% F1 [Source 4]", "45ms p95 latency [Source 4]"],
                            "strengths": ["Sub-50ms p95 latency [Source 4]"],
                            "limitations": ["Not found in the provided document."],
                            "unique_topics": ["HNSW indexing"],
                            "cited_sources": [3, 4],
                        }
                    ),
                    "mock-model",
                )
            stage_calls.append("synthesize")
            return (
                json.dumps(
                    {
                        "overview": "GraphRAG improves multi-hop accuracy (+12.3% F1) on HotpotQA while Flat Vector RAG achieves 18x lower p95 latency.",
                        "side_by_side": [
                            {
                                "dimension": "HotpotQA F1",
                                "document_a": "86.4% F1 [Source 2]",
                                "document_b": "74.1% F1 [Source 4]",
                                "key_difference": "GraphRAG leads by 12.3 points",
                                "source_numbers_a": [2, 4],  # 4 belongs to Doc B — MUST be stripped from A!
                                "source_numbers_b": [4],
                            }
                        ],
                        "similarities": [
                            {
                                "point": "Shared HotpotQA evaluation",
                                "details": "Both evaluate retrieval on HotpotQA.",
                                "category": "dataset",
                                "significance": "Allows direct F1 and latency comparison.",
                                "source_numbers_a": [2],
                                "source_numbers_b": [4],
                                "source_numbers": [2, 4],
                            }
                        ],
                        "differences": [
                            {
                                "point": "Latency vs Accuracy trade-off",
                                "details": "820ms vs 45ms p95 latency.",
                                "category": "results",
                                "significance": "Determines suitability for real-time vs deep QA.",
                                "source_numbers_a": [2],
                                "source_numbers_b": [4],
                                "source_numbers": [2, 4],
                            }
                        ],
                        "methodology_comparison": [
                            {
                                "dimension": "Index Structure",
                                "document_a": "Entity knowledge graph",
                                "document_b": "Flat HNSW vector index",
                                "key_difference": "Multi-hop traversal vs single-hop NN search",
                                "source_numbers_a": [1],
                                "source_numbers_b": [3],
                            }
                        ],
                        "results_metrics_comparison": [
                            {
                                "dimension": "p95 Latency",
                                "document_a": "820ms",
                                "document_b": "45ms",
                                "key_difference": "18.2x latency gap",
                                "source_numbers_a": [2],
                                "source_numbers_b": [4],
                            }
                        ],
                        "conflicting_information": [
                            {
                                "point": "Accuracy superiority claim",
                                "details": "Doc B claims flat indexing beats graph indexing on accuracy, while Doc A reports 86.4% vs 74.1% F1.",
                                "category": "contradiction",
                                "significance": "Directly incompatible empirical conclusion.",
                                "source_numbers_a": [2],
                                "source_numbers_b": [4],
                                "source_numbers": [2, 4],
                            },
                            {
                                "point": "One-sided bogus conflict",
                                "details": "Mentions only Doc A indexing cost.",
                                "category": "contradiction",
                                "significance": "Invalid",
                                "source_numbers_a": [2],
                                "source_numbers_b": [],
                                "source_numbers": [2],
                            },
                        ],
                        "missing_information": {
                            "missing_in_first": ["Quantization or HNSW tuning details"],
                            "missing_in_second": ["Indexing cost measurements"],
                            "research_gaps": ["No hybrid Graph+Vector latency benchmark"],
                        },
                        "strengths_and_weaknesses": {
                            "document_a_strengths": ["86.4% F1 on multi-hop HotpotQA"],
                            "document_a_weaknesses": ["3.5x indexing cost, 820ms p95 latency"],
                            "document_b_strengths": ["45ms p95 latency"],
                            "document_b_weaknesses": ["Lower F1 (74.1%)"],
                        },
                        "important_observations": ["Trade-off favors GraphRAG for offline synthesis and Flat RAG for real-time chat."],
                        "final_summary": "Choose GraphRAG when multi-hop accuracy outweighs latency/cost; choose Flat RAG for sub-50ms interactive search.",
                        "cited_sources": [1, 2, 3, 4, 99],  # 99 invalid — MUST be rejected!
                    }
                ),
                "mock-model",
            )

        monkeypatch.setattr(llm_service, "generate_chat_completion", fake_compare_llm)

        report = comparison_service.compare_documents(db, user_a, [doc_a.id, doc_b.id], settings=settings, focus="HotpotQA accuracy and latency")
        assert stage_calls == ["extract_a", "extract_b", "synthesize"]
        assert report.document_types == ["research_paper", "research_paper"]
        assert report.coverage is not None and report.coverage.coverage_pct == 100.0
        assert len(report.side_by_side) == 1
        assert report.side_by_side[0].source_numbers_a == [2]  # Cross-doc ID 4 stripped!
        assert report.side_by_side[0].source_numbers_b == [4]
        assert len(report.methodology_comparison) == 1
        assert len(report.results_metrics_comparison) == 1
        assert len(report.conflicting_information) == 1  # One-sided bogus conflict dropped!
        assert report.rejected_citations_count >= 3  # Doc B's 3 in extract_a + 4 in Doc A slot + 99
        assert any("unverified contradiction" in w.lower() for w in report.validation_warnings)
        assert report.missing_information.research_gaps == ["No hybrid Graph+Vector latency benchmark"]
        assert report.strengths_and_weaknesses.document_a_strengths == ["86.4% F1 on multi-hop HotpotQA"]

        # Legacy Phase 5 comparison record deserializes cleanly
        legacy = StudyMaterial(
            user_id=user_a.id,
            document_id=None,
            material_type="comparison",
            payload={
                "document_ids": [str(doc_a.id), str(doc_b.id)],
                "document_titles": [doc_a.title, doc_b.title],
                "overview": "Legacy overview",
                "similarities": [{"point": "Sim", "details": "Det", "source_numbers": [1]}],
                "differences": [],
                "conflicting_information": [],
                "missing_information": {"missing_in_first": [], "missing_in_second": []},
                "important_observations": [],
                "final_summary": "Legacy summary",
                "citations": [],
                "model_used": "old-model",
            },
        )
        db.add(legacy)
        db.commit()
        listed = comparison_service.list_comparisons(db, user_a)
        assert len(listed) == 2

        # Cross-user isolation enforced
        with pytest.raises(Exception):
            comparison_service.compare_documents(db, user_b, [doc_a.id, doc_b.id], settings=settings)

    engine.dispose()
