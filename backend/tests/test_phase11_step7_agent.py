"""Phase 11 Step 7 tests for Research Agent tuning: balanced retrieval, diversity, strict citations, coverage, budgets, and cancellation."""

import json
from pathlib import Path
import threading
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.agents import nodes, tools
from app.agents.graph import build_research_graph
from app.agents.tools import AgentCancelledError, AgentToolContext, execute_agent_tool
from app.config import Settings
from app.models.entities import Base, Document, DocumentChunk
from app.services import embedding_service, llm_service
from app.utils.auth import AuthenticatedUser


class _DummyEmbedModel:
    def encode(self, texts, normalize_embeddings=True, **kwargs):
        return np.array([[1.0] + [0.0] * 383 for _ in texts])


def test_retrieve_document_context_captures_late_sections_and_reports_coverage(tmp_path: Path) -> None:
    db_path = tmp_path / "agent_ctx.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    user = AuthenticatedUser(id=uuid4(), email="a@example.com", role="authenticated")
    settings = Settings(_env_file=None, DATABASE_URL=f"sqlite:///{db_path.as_posix()}", OPENROUTER_API_KEY="k")

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as db:
        doc = Document(
            user_id=user.id,
            title="Long Agent Paper",
            original_filename="long_agent.pdf",
            file_type="pdf",
            processing_status="completed",
            total_pages=10,
        )
        db.add(doc)
        db.flush()
        filler = "Background commentary on standard retrieval workflows and historical indexing strategies. " * 6
        contents = [
            f"# Abstract\nIntroductory overview. {filler}"[:620],
            f"Background A\n{filler}"[:620],
            f"Background B\n{filler}"[:620],
            f"Background C\n{filler}"[:620],
            f"Background D\n{filler}"[:620],
            f"Background E\n{filler}"[:620],
            ("## 4. Quantitative Results\n| System | Recall@10 | Latency |\n| Hybrid-RRF | 94.2% | 22ms |\n" + filler)[:620],
            f"Qualitative notes. {filler}"[:620],
            ("## 5. Limitations\nMemory reaches 4.8 GB at 1M vectors; degrades past 500 QPS. " + filler)[:620],
            ("## 6. Conclusion\nHybrid-RRF balances recall and latency. " + filler)[:620],
        ]
        for idx, body in enumerate(contents):
            db.add(
                DocumentChunk(
                    document_id=doc.id,
                    user_id=user.id,
                    chunk_index=idx,
                    page_number=idx + 1,
                    content=body,
                    embedding=[0.1] * 384,
                )
            )
        db.commit()

        ctx = AgentToolContext(db=db, user=user, settings=settings, allowed_document_ids=[doc.id])
        evidence, summary, record = execute_agent_tool(
            ctx, "retrieve_document_context", {"document_id": str(doc.id), "max_chunks": 4}
        )
        chunk_indices = {item["chunk_index"] for item in evidence}
        assert 6 in chunk_indices  # Late p.7 quantitative results captured!
        assert 8 in chunk_indices  # Late p.9 limitations captured!
        assert "4/10 balanced context chunk(s)" in summary
        assert "40.0%" in summary
        assert record.status == "success"

    engine.dispose()


def test_agent_multidoc_diversity_and_user_isolation(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "agent_div.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    user_a = AuthenticatedUser(id=uuid4(), email="a@example.com", role="authenticated")
    user_b = AuthenticatedUser(id=uuid4(), email="b@example.com", role="authenticated")
    settings = Settings(_env_file=None, DATABASE_URL=f"sqlite:///{db_path.as_posix()}", OPENROUTER_API_KEY="k")

    monkeypatch.setattr(embedding_service, "get_embedding_model", lambda s: _DummyEmbedModel())

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as db:
        doc1 = Document(user_id=user_a.id, title="Doc A", original_filename="a.pdf", file_type="pdf", processing_status="completed")
        doc2 = Document(user_id=user_a.id, title="Doc B", original_filename="b.pdf", file_type="pdf", processing_status="completed")
        doc_secret = Document(user_id=user_b.id, title="Secret", original_filename="s.pdf", file_type="pdf", processing_status="completed")
        db.add_all([doc1, doc2, doc_secret])
        db.flush()

        for i in range(4):
            db.add(DocumentChunk(document_id=doc1.id, user_id=user_a.id, chunk_index=i, page_number=i + 1, content=f"Hybrid latency evaluation part {i}", embedding=[1.0] + [0.0] * 383))
        db.add(DocumentChunk(document_id=doc2.id, user_id=user_a.id, chunk_index=0, page_number=1, content="Hybrid latency sparse alternative evaluation", embedding=[0.95] + [0.0] * 383))
        db.add(DocumentChunk(document_id=doc_secret.id, user_id=user_b.id, chunk_index=0, page_number=1, content="Hybrid latency confidential user B", embedding=[1.0] + [0.0] * 383))
        db.commit()

        ctx = AgentToolContext(db=db, user=user_a, settings=settings)
        evidence, summary, _ = execute_agent_tool(ctx, "hybrid_search", {"query": "hybrid latency evaluation", "limit": 6})
        doc_ids = {item["document_id"] for item in evidence}
        assert str(doc1.id) in doc_ids
        assert str(doc2.id) in doc_ids
        assert str(doc_secret.id) not in doc_ids
        assert "2 document(s)" in summary

    engine.dispose()


def test_dynamic_evidence_budget_curation_and_strict_zero_fallback_citations() -> None:
    # 18 evidence items should ALL fit with dynamic per-item budgeting (old code silently dropped 13..18!)
    doc_a = str(uuid4())
    doc_b = str(uuid4())
    evidence = [
        {
            "source_number": i,
            "chunk_id": str(uuid4()),
            "document_id": doc_a if i <= 15 else doc_b,
            "document_title": "Doc A" if i <= 15 else "Doc B",
            "filename": "a.pdf" if i <= 15 else "b.pdf",
            "chunk_index": i,
            "page_number": i,
            "content": f"Finding {i}: Recall@10 = {80 + i * 0.5}% " + ("detail " * 80),
            "excerpt": f"Excerpt {i}",
            "score": 0.9 - (i * 0.01),
        }
        for i in range(1, 19)
    ]
    block, included, omitted = nodes._format_evidence_block_budgeted(evidence, max_total_chars=12500)
    assert len(included) == 18
    assert omitted == 0
    assert "[Source 18]" in block

    # Tight budget discloses omitted count honestly instead of silently dropping!
    _, tight_inc, tight_omit = nodes._format_evidence_block_budgeted(evidence, max_total_chars=2500)
    assert tight_omit > 0
    assert len(tight_inc) + tight_omit == 18

    # Diverse curation preserves minority doc_b even when ranked lower
    curated = nodes._curate_evidence_diverse(evidence, max_items=4)
    assert any(item["document_id"] == doc_b for item in curated)

    # Zero silent 6-citation fallback when report cites only invalid [Source 99]!
    state = {
        "evidence_collection": evidence[:4],
        "final_report": {
            "executive_summary": "Summary with invalid ref [Source 99].",
            "conclusion": "Done.",
            "major_findings": [
                {
                    "finding": "Bogus claim [Source 99]",
                    "agreement_type": "corroborated",
                    "evidence_type": "fact",
                    "supporting_sources": [99],
                }
            ],
            "methods_and_details": ["Method using bogus [Source 88]"],
            "research_opportunities": [],
            "_candidate_cited_sources": [99],
        },
    }
    out = nodes.citation_validation_node(state, None)  # type: ignore[arg-type]
    assert out["citations"] == []  # NO silent 6-chunk fallback!
    assert out["final_report"]["validated_citations"] == []
    assert out["rejected_citations_count"] >= 3
    assert out["final_report"]["major_findings"][0]["is_supported"] is False


def test_agent_report_only_task_budgets_coverage_and_cancellation(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "agent_flow.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    user = AuthenticatedUser(id=uuid4(), email="u@example.com", role="authenticated")
    settings = Settings(_env_file=None, DATABASE_URL=f"sqlite:///{db_path.as_posix()}", OPENROUTER_API_KEY="k")

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as db:
        doc = Document(user_id=user.id, title="Study Paper", original_filename="study.pdf", file_type="pdf", processing_status="completed", total_pages=3)
        db.add(doc)
        db.flush()
        chunk = DocumentChunk(document_id=doc.id, user_id=user.id, chunk_index=0, page_number=1, content="Abstract: Hybrid RRF achieves 94.2% recall.", embedding=[0.1] * 384)
        db.add(chunk)
        db.commit()

        prior_ev = [
            {
                "evidence_id": str(chunk.id),
                "source_number": 1,
                "document_id": str(doc.id),
                "filename": "study.pdf",
                "document_title": "Study Paper",
                "chunk_id": str(chunk.id),
                "chunk_index": 0,
                "page_number": 1,
                "excerpt": "Hybrid RRF achieves 94.2% recall.",
                "content": "Abstract: Hybrid RRF achieves 94.2% recall.",
                "tool_used": "hybrid_search",
                "score": 0.9,
            }
        ]

        seen_calls = []

        def fake_llm(messages, settings, http_client=None, temperature=None, max_tokens=None):
            seen_calls.append({"temp": temperature, "max_tokens": max_tokens, "prompt": messages[-1]["content"]})
            return (
                json.dumps(
                    {
                        "executive_summary": "Hybrid RRF achieves 94.2% recall [Source 1].",
                        "research_objective": "Synthesize recall finding",
                        "research_methodology": "Reused prior evidence.",
                        "major_findings": [
                            {
                                "finding": "Hybrid RRF achieves 94.2% recall [Source 1].",
                                "agreement_type": "corroborated",  # Only 1 doc -> MUST downgrade to single_source!
                                "evidence_type": "fact",
                                "supporting_sources": [1],
                            }
                        ],
                        "methods_and_details": ["RRF rank fusion [Source 1]"],
                        "research_opportunities": ["Evaluate latency under 500 QPS."],
                        "conclusion": "Recall is 94.2%.",
                        "cited_sources": [1],
                    }
                ),
                "mock-model",
            )

        monkeypatch.setattr(llm_service, "generate_chat_completion", fake_llm)

        ctx = AgentToolContext(db=db, user=user, settings=settings, allowed_document_ids=[doc.id])
        graph = build_research_graph(ctx)

        # Report-only run skips retrieval & uses task-specific agent_report preset (max_tokens=2600, temp=0.1)
        result = graph.invoke(
            {
                "user_id": str(user.id),
                "research_query": "Write a concise report from prior evidence",
                "session_id": "sess-1",
                "execution_id": "exec-1",
                "scope_type": "document",
                "scope_id": str(doc.id),
                "document_ids": [str(doc.id)],
                "prior_evidence": prior_ev,
                "reuse_previous_evidence": True,
                "report_only": True,
                "max_iterations": 2,
            },
            config={"configurable": {"thread_id": f"{user.id}:sess-1:exec-1"}},
        )
        assert "research_retrieval" not in result["nodes_executed"]
        assert len(seen_calls) == 1  # Bounded: only 1 synthesis LLM call!
        assert seen_calls[0]["max_tokens"] == 2600
        assert seen_calls[0]["temp"] == 0.1
        report = result["final_report"]
        assert report["evidence_inspected_count"] == 1
        assert report["omitted_evidence_count"] == 0
        assert "Synthesized all 1 collected excerpt(s)" in report["coverage_note"]
        assert report["methods_and_details"] == ["RRF rank fusion [Source 1]"]
        assert report["research_opportunities"] == ["Evaluate latency under 500 QPS."]
        # Single-doc corroboration downgraded cleanly
        assert report["major_findings"][0]["agreement_type"] == "single_source"

        # Cancellation raises AgentCancelledError immediately
        cancel_ev = threading.Event()
        cancel_ev.set()
        cancelled_ctx = AgentToolContext(db=db, user=user, settings=settings, cancel_event=cancel_ev)
        with pytest.raises(AgentCancelledError):
            nodes._call_structured_with_fallback(
                [{"role": "user", "content": "hi"}],
                nodes._QueryUnderstandingOutput,
                cancelled_ctx,
                lambda: nodes._QueryUnderstandingOutput(research_objective="x"),
            )

    engine.dispose()
