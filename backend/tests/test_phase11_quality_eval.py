"""Phase 11 Step 8: Reusable deterministic AI Quality Evaluation Suite across all 6 features.

Covers: groundedness, citation validity, citation ownership, late-section coverage, completeness,
hallucination resistance, technical fidelity, consistency, duplicate control, and budget compliance.
"""

import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.agents import nodes
from app.agents.graph import build_research_graph
from app.agents.tools import AgentToolContext, execute_agent_tool
from app.config import Settings
from app.models.entities import Base, Document, DocumentChunk
from app.schemas.chat import ChatAskRequest
from app.schemas.intelligence import StudyGenerateRequest
from app.services import (
    comparison_service,
    document_context_service,
    embedding_service,
    llm_service,
    rag_service,
    research_service,
    study_service,
    summarization_service,
)
from app.utils.auth import AuthenticatedUser


class _DummyEmbedModel:
    def encode(self, texts, normalize_embeddings=True, **kwargs):
        return np.array([[1.0] + [0.0] * 383 for _ in texts])


def _seed_eval_corpus(db, user_a_id, user_b_id):
    """Create a realistic synthetic multi-document evaluation corpus (never touches real user docs)."""
    long_paper = Document(
        user_id=user_a_id,
        title="Hybrid RRF Retrieval Evaluation",
        original_filename="hybrid_rrf_eval.pdf",
        file_type="pdf",
        processing_status="completed",
        total_pages=10,
    )
    conflict_paper = Document(
        user_id=user_a_id,
        title="Sparse BM25 Production Study",
        original_filename="bm25_prod.pdf",
        file_type="pdf",
        processing_status="completed",
        total_pages=4,
    )
    tech_doc = Document(
        user_id=user_a_id,
        title="FastAPI Vector Service Spec",
        original_filename="vector_spec.md",
        file_type="txt",
        processing_status="completed",
        total_pages=2,
    )
    short_general = Document(
        user_id=user_a_id,
        title="Quarterly Project Notes",
        original_filename="q4_notes.txt",
        file_type="txt",
        processing_status="completed",
        total_pages=1,
    )
    secret_doc = Document(
        user_id=user_b_id,
        title="Confidential User B Report",
        original_filename="secret_b.pdf",
        file_type="pdf",
        processing_status="completed",
        total_pages=1,
    )
    db.add_all([long_paper, conflict_paper, tech_doc, short_general, secret_doc])
    db.flush()

    filler = "Standard preprocessing commentary covering tokenization, stop-word removal, and batch ingestion notes. " * 6
    paper_chunks = [
        (0, 1, f"# Abstract\nWe evaluate hybrid RRF methodology combining 384-d MiniLM dense vectors and BM25 on MS MARCO. Formula: RRF(d) = sum(1 / (k + rank(d))), k=60. {filler}"[:620]),
        (1, 2, f"Background A\n{filler}"[:620]),
        (2, 3, f"Background B\n{filler}"[:620]),
        (3, 4, f"Background C\n{filler}"[:620]),
        (4, 5, f"Background D\n{filler}"[:620]),
        (5, 6, f"Background E\n{filler}"[:620]),
        (6, 7, ("## 4. Quantitative Results\n| System | Recall@10 | p95 Latency |\n| Hybrid-RRF | 94.2% | 22ms |\nOutperforms BM25 by +14.3% (p < 0.01). " + filler)[:620]),
        (7, 8, f"Qualitative analyst observations on retrieval ranking diversity. {filler}"[:620]),
        (8, 9, ("## 5. Limitations & Assumptions\nAssumes L2-normalized embeddings. Memory reaches 4.8 GB at 1M vectors; degrades past 500 QPS without quantization. " + filler)[:620]),
        (9, 10, ("## 6. Conclusion\nHybrid-RRF is optimal for recall-critical QA under a sub-50ms latency SLA. " + filler)[:620]),
    ]
    for idx, page, content in paper_chunks:
        db.add(DocumentChunk(document_id=long_paper.id, user_id=user_a_id, chunk_index=idx, page_number=page, content=content, embedding=[0.99] + [0.0] * 383))

    db.add_all(
        [
            DocumentChunk(document_id=conflict_paper.id, user_id=user_a_id, chunk_index=0, page_number=1, content="# Abstract\nProduction BM25 sparse retrieval benchmark on MS MARCO dataset.", embedding=[0.95] + [0.0] * 383),
            DocumentChunk(document_id=conflict_paper.id, user_id=user_a_id, chunk_index=1, page_number=4, content="## Results\nBM25 achieves 9ms latency and claims sparse lexical retrieval outperforms dense retrieval on accuracy.", embedding=[0.94] + [0.0] * 383),
            DocumentChunk(document_id=tech_doc.id, user_id=user_a_id, chunk_index=0, page_number=1, content="## System Architecture\nFastAPI service with Docker deployment, Kubernetes autoscaling, PostgreSQL pgvector schema, API endpoint authentication, and security configuration.", embedding=[0.3] + [0.0] * 383),
            DocumentChunk(document_id=tech_doc.id, user_id=user_a_id, chunk_index=1, page_number=2, content="## Configuration\nRATE_LIMIT=20/60s, TIMEOUT=60s, MAX_UPLOAD_MB=25, HNSW m=16 ef_construction=64.", embedding=[0.25] + [0.0] * 383),
            DocumentChunk(document_id=short_general.id, user_id=user_a_id, chunk_index=0, page_number=1, content="Team meeting summary: Q4 office schedule, travel approvals, and documentation cleanup deadlines.", embedding=[0.1] + [0.0] * 383),
            DocumentChunk(document_id=secret_doc.id, user_id=user_b_id, chunk_index=0, page_number=1, content="CONFIDENTIAL_USER_B Hybrid-RRF secret metric 99.9% MS MARCO.", embedding=[1.0] + [0.0] * 383),
        ]
    )
    db.commit()
    return {
        "long_paper": long_paper,
        "conflict_paper": conflict_paper,
        "tech_doc": tech_doc,
        "short_general": short_general,
        "secret_doc": secret_doc,
    }


def test_deterministic_benchmarks_before_vs_after(tmp_path: Path) -> None:
    """Measure real before-vs-after recall, citation leakage, and agent evidence preservation."""
    db_path = tmp_path / "eval_bench.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    user_a = AuthenticatedUser(id=uuid4(), email="a@example.com", role="authenticated")
    user_b = AuthenticatedUser(id=uuid4(), email="b@example.com", role="authenticated")

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as db:
        docs = _seed_eval_corpus(db, user_a.id, user_b.id)
        all_chunks = document_context_service.load_ordered_chunks_for_documents(db, user_a, [docs["long_paper"]])
        late_facts = ["94.2%", "22ms", "4.8 GB", "500 QPS"]

        # Benchmark 1: Legacy sequential fill vs Phase 11 balanced signal-aware selection (budget=3000 chars)
        legacy_sel = []
        used = 0
        for cand in [all_chunks[0], all_chunks[-1], all_chunks[len(all_chunks) // 2], *all_chunks[1:-1]]:
            cost = len(cand.content) + 120
            if legacy_sel and used + cost > 3000:
                continue
            if cand.chunk_id not in {c.chunk_id for c in legacy_sel}:
                legacy_sel.append(cand)
                used += cost
        legacy_text = " ".join(c.content for c in legacy_sel)
        legacy_recall = sum(1 for f in late_facts if f in legacy_text) / len(late_facts)

        new_sel, cov = document_context_service.select_balanced_chunks(
            db, user_a, docs["long_paper"], query=None, max_chars=3000, settings=None, all_chunks=all_chunks
        )
        new_text = " ".join(c.content for c in new_sel)
        new_recall = sum(1 for f in late_facts if f in new_text) / len(late_facts)

        # Benchmark 2: Citation leakage when LLM emits only invalid [Source 99]
        _, src_map = document_context_service.format_sources_block(all_chunks[:4], start_index=1)
        legacy_fallback = document_context_service.resolve_citations([99], src_map, fallback_limit=6, allow_fallback=True)
        strict_result = document_context_service.resolve_citations([99], src_map, allow_fallback=False)

        # Benchmark 3: Research Agent evidence visibility for 18 curated chunks
        ev18 = [
            {
                "source_number": i,
                "chunk_id": str(uuid4()),
                "document_id": str(docs["long_paper"].id),
                "document_title": "Hybrid RRF",
                "filename": "hybrid_rrf_eval.pdf",
                "chunk_index": i,
                "page_number": i,
                "content": f"Metric {i}: Recall={80 + i * 0.5}% " + ("x " * 260),
                "excerpt": f"Metric {i}",
                "score": 0.8,
            }
            for i in range(1, 19)
        ]
        legacy_agent_visible = 12  # Previous hardcoded max_items=12 in nodes._format_evidence_block
        _, inc_nums, omit_cnt = nodes._format_evidence_block_budgeted(ev18, max_total_chars=12500)

        print("\n=== PHASE 11 DETERMINISTIC BENCHMARKS ===")
        print(f"Late-section fact recall (4 facts, 3000-char budget): legacy={legacy_recall:.0%} ({len(legacy_sel)}/10 chunks) -> new={new_recall:.0%} ({cov['analyzed_chunks']}/10 chunks)")
        print(f"Bogus-citation [Source 99] fallback leak count: legacy={len(legacy_fallback)} -> strict={len(strict_result)}")
        print(f"Agent evidence items visible (18 curated): legacy={legacy_agent_visible}/18 ({legacy_agent_visible/18:.1%}) -> new={len(inc_nums)}/18 ({len(inc_nums)/18:.1%}), omitted={omit_cnt}")
        print("=========================================")

        assert new_recall > legacy_recall
        assert new_recall == 1.0
        assert len(legacy_fallback) == 4  # All 4 chunks leaked as fake citations under legacy fallback
        assert len(strict_result) == 0
        assert len(inc_nums) == 18 and omit_cnt == 0

    engine.dispose()


def test_full_six_feature_quality_rubric_evaluation(tmp_path: Path, monkeypatch) -> None:
    """Deterministic quality rubric covering all 6 AI features in one reusable suite."""
    db_path = tmp_path / "eval_six.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    user_a = AuthenticatedUser(id=uuid4(), email="a@example.com", role="authenticated")
    user_b = AuthenticatedUser(id=uuid4(), email="b@example.com", role="authenticated")
    settings = Settings(
        _env_file=None,
        DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
        OPENROUTER_API_KEY="k",
        PHASE5_BATCH_MAX_CHARS=3000,
    )
    monkeypatch.setattr(embedding_service, "get_embedding_model", lambda s: _DummyEmbedModel())

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as db:
        docs = _seed_eval_corpus(db, user_a.id, user_b.id)
        p_id = docs["long_paper"].id
        c_id = docs["conflict_paper"].id
        t_id = docs["tech_doc"].id
        g_id = docs["short_general"].id

        # 1. Doc-type detection rubric across all 3 document classes
        for doc_obj, expected_type in [
            (docs["long_paper"], "research_paper"),
            (docs["tech_doc"], "technical_doc"),
            (docs["short_general"], "general"),
        ]:
            d_chunks = document_context_service.load_ordered_chunks_for_documents(db, user_a, [doc_obj])
            assert document_context_service.detect_document_type(d_chunks, doc_obj.title, doc_obj.original_filename) == expected_type

        # 2. RAG Chat rubric (technical fidelity, isolation, invalid citation rejection, multi-doc diversity)
        def fake_rag(messages, settings, http_client=None, temperature=None, max_tokens=None):
            assert "CONFIDENTIAL_USER_B" not in messages[-1]["content"]
            return (
                "RRF(d) = sum(1 / (k + rank(d))) with k=60 [Source 1]. "
                "Hybrid-RRF reaches 94.2% Recall@10 at 22ms [Source 1]. "
                "Fake citation [Source 99].",
                "mock-model",
            )

        monkeypatch.setattr(llm_service, "generate_chat_completion", fake_rag)
        rag_res = rag_service.ask_question(
            db,
            user_a,
            ChatAskRequest(question="Compare the RRF formula, latency, and recall across documents"),
            settings,
            embedding_model_override=_DummyEmbedModel(),
        )
        assert rag_res.query_intent == "comparative"
        assert "RRF(d)" in rag_res.answer and "94.2%" in rag_res.answer
        assert rag_res.rejected_citations_count == 1
        assert all(c.source_number != 99 for c in rag_res.citations)
        assert all("secret_b" not in c.filename for c in rag_res.citations)

        # 3. Summarizer rubric (completeness, late metrics/limitations, honest partial coverage, strict citations)
        def fake_sum(messages, settings, http_client=None, temperature=None, max_tokens=None):
            return (
                json.dumps(
                    {
                        "document_type": "research_paper",
                        "overview": "Hybrid-RRF achieves 94.2% Recall@10 at 22ms [Source 1].",
                        "methodology_and_details": ["RRF k=60 with 384-d MiniLM"],
                        "important_findings": ["94.2% Recall@10, 22ms p95 latency [Source 2]"],
                        "limitations": ["4.8 GB RAM at 1M vectors; degrades past 500 QPS [Source 3]"],
                        "cited_sources": [1, 2, 3, 99],
                    }
                ),
                "mock-model",
            )

        monkeypatch.setattr(llm_service, "generate_chat_completion", fake_sum)
        sum_res = summarization_service.summarize_documents(db, user_a, [p_id], "short", settings)
        assert sum_res.coverage is not None and sum_res.coverage.is_partial is True
        assert sum_res.rejected_citations_count >= 1
        assert any("4.8 GB" in lim for lim in sum_res.limitations)

        # 4. Comparison rubric (2-stage, doc ownership, two-sided contradiction enforcement, missing info)
        def fake_cmp(messages, settings, http_client=None, temperature=None, max_tokens=None):
            prompt = messages[-1]["content"]
            if "Target: Document A" in prompt:
                return (
                    json.dumps(
                        {
                            "document_type": "research_paper",
                            "scope_summary": "Hybrid-RRF on MS MARCO.",
                            "fields": [{"dimension": "Quantitative results", "value": "94.2% Recall@10, 22ms", "source_numbers": [2]}],
                            "key_metrics_and_results": ["94.2% Recall@10"],
                            "cited_sources": [1, 2],
                        }
                    ),
                    "mock-model",
                )
            if "Target: Document B" in prompt:
                return (
                    json.dumps(
                        {
                            "document_type": "research_paper",
                            "scope_summary": "BM25 production benchmark.",
                            "fields": [{"dimension": "Quantitative results", "value": "9ms latency", "source_numbers": [6]}],
                            "key_metrics_and_results": ["9ms latency"],
                            "cited_sources": [5, 6],
                        }
                    ),
                    "mock-model",
                )
            return (
                json.dumps(
                    {
                        "overview": "Compares Hybrid-RRF vs BM25.",
                        "side_by_side": [
                            {
                                "dimension": "Latency",
                                "document_a": "22ms",
                                "document_b": "9ms",
                                "key_difference": "BM25 is faster",
                                "source_numbers_a": [2, 6],  # 6 belongs to B -> MUST strip!
                                "source_numbers_b": [6],
                            }
                        ],
                        "conflicting_information": [
                            {
                                "point": "Accuracy winner",
                                "details": "Incompatible accuracy claims",
                                "source_numbers_a": [2],
                                "source_numbers_b": [6],
                                "source_numbers": [2, 6],
                            },
                            {
                                "point": "Invalid one-sided conflict",
                                "details": "Missing B",
                                "source_numbers_a": [2],
                                "source_numbers_b": [],
                                "source_numbers": [2],
                            },
                        ],
                        "missing_information": {"missing_in_first": [], "missing_in_second": ["Memory footprint"], "research_gaps": ["Quantized hybrid SLA"]},
                        "final_summary": "Trade-off between 94.2% recall and 9ms latency.",
                        "cited_sources": [1, 2, 5, 6],
                    }
                ),
                "mock-model",
            )

        monkeypatch.setattr(llm_service, "generate_chat_completion", fake_cmp)
        cmp_res = comparison_service.compare_documents(db, user_a, [p_id, c_id], settings)
        assert cmp_res.side_by_side[0].source_numbers_a == [2]
        assert len(cmp_res.conflicting_information) == 1
        assert cmp_res.rejected_citations_count >= 1
        assert cmp_res.coverage is not None and cmp_res.coverage.is_partial is True

        # 5. Study Mode rubric (dedup control, distinct options, invalid source flagged)
        def fake_study(messages, settings, http_client=None, temperature=None, max_tokens=None):
            return (
                json.dumps(
                    {
                        "questions": [
                            {"question": "What is the RRF constant k?", "options": ["10", "30", "60", "100"], "correct_index": 2, "explanation": "k=60.", "cognitive_level": "recall", "topic": "Formula", "source_number": 1},
                            {"question": "What is the RRF constant k in the paper?", "options": ["10", "30", "60", "100"], "correct_index": 2, "explanation": "Dup.", "cognitive_level": "recall", "topic": "Formula", "source_number": 1},
                            {"question": "What happens past 500 QPS?", "options": ["Latency degrades", "Faster writes", "No change", "Zero RAM"], "correct_index": 0, "explanation": "Degrades.", "cognitive_level": "scenario", "topic": "Limits", "source_number": 99},
                        ]
                    }
                ),
                "mock-model",
            )

        monkeypatch.setattr(llm_service, "generate_chat_completion", fake_study)
        study_res = study_service.generate_study_material(
            db, user_a, StudyGenerateRequest(document_ids=[p_id], material_type="mcq", difficulty="hard", count=4), settings
        )
        assert study_res.duplicates_removed_count == 1
        assert study_res.rejected_citations_count == 1
        assert any(q.is_source_verified is False and q.source_document is None for q in study_res.mcqs)

        # 6. Research Intelligence rubric (epistemic separation, 2-source contradiction, strict citations)
        def fake_research(messages, settings, http_client=None, temperature=None, max_tokens=None):
            if "Extract ALL important grounded evidence" in messages[-1]["content"]:
                return (
                    json.dumps({"findings": [{"finding": "94.2% Recall@10", "source_number": 1}], "cited_sources": [1]}),
                    "mock-model",
                )
            return (
                json.dumps(
                    {
                        "document_type": "research_paper",
                        "executive_overview": "Hybrid vs BM25.",
                        "key_findings": [
                            {"finding": "94.2% Recall@10 at 22ms", "evidence_type": "direct_finding", "source_number": 1},
                            {"finding": "Bogus claim", "evidence_type": "direct_finding", "source_number": 99},
                        ],
                        "inferences": [{"finding": "Quantization may lift 500 QPS ceiling", "evidence_type": "inference", "source_number": 1}],
                        "contradictions": [{"point": "Accuracy winner", "details": "Disagree", "source_numbers": [1, 2]}],
                        "research_opportunities": ["Benchmark quantized RRF"],
                        "cited_sources": [1, 2],
                    }
                ),
                "mock-model",
            )

        monkeypatch.setattr(llm_service, "generate_chat_completion", fake_research)
        res_settings = Settings(_env_file=None, DATABASE_URL=f"sqlite:///{db_path.as_posix()}", OPENROUTER_API_KEY="k", PHASE5_BATCH_MAX_CHARS=20000)
        res_out = research_service.analyze_documents(db, user_a, [p_id, c_id], res_settings)
        assert res_out.key_findings[1].is_source_verified is False and res_out.key_findings[1].source_number is None
        assert len(res_out.inferences) == 1
        assert len(res_out.contradictions) == 1
        assert len(res_out.research_opportunities) == 1

        # 7. Research Agent rubric (balanced late retrieval + bounded report_only + strict citations)
        agent_ctx = AgentToolContext(db=db, user=user_a, settings=res_settings, allowed_document_ids=[p_id])
        ev, _, _ = execute_agent_tool(agent_ctx, "retrieve_document_context", {"document_id": str(p_id), "max_chunks": 4})
        assert {e["chunk_index"] for e in ev} >= {6, 8}  # Captures late p.7 & p.9!

        def fake_agent(messages, settings, http_client=None, temperature=None, max_tokens=None):
            return (
                json.dumps(
                    {
                        "executive_summary": "Balanced late findings synthesized [Source 1].",
                        "research_objective": "Verify eval suite",
                        "research_methodology": "Reused validated prior evidence.",
                        "major_findings": [{"finding": "94.2% Recall@10", "agreement_type": "corroborated", "evidence_type": "fact", "supporting_sources": [1]}],
                        "methods_and_details": ["RRF k=60 [Source 1]"],
                        "research_opportunities": ["Quantization study"],
                        "conclusion": "Done.",
                        "cited_sources": [1],
                    }
                ),
                "mock-model",
            )

        monkeypatch.setattr(llm_service, "generate_chat_completion", fake_agent)
        graph = build_research_graph(agent_ctx)
        agent_res = graph.invoke(
            {
                "user_id": str(user_a.id),
                "research_query": "Synthesize existing findings",
                "session_id": "eval-s",
                "execution_id": "eval-e",
                "scope_type": "document",
                "scope_id": str(p_id),
                "document_ids": [str(p_id)],
                "prior_evidence": ev[:1],
                "reuse_previous_evidence": True,
                "report_only": True,
                "max_iterations": 1,
            },
            config={"configurable": {"thread_id": f"{user_a.id}:eval-s:eval-e"}},
        )
        assert agent_res["final_report"]["major_findings"][0]["agreement_type"] == "single_source"
        assert "research_retrieval" not in agent_res["nodes_executed"]
        assert agent_res["final_report"]["evidence_inspected_count"] == 1

    engine.dispose()
