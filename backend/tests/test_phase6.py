"""Phase 6 tests for the autonomous LangGraph Research Agent, controlled tools, SSE, sessions, and safety."""

from pathlib import Path
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.agents.tools import (
    AgentToolContext,
    AgentToolPermissionError,
    execute_agent_tool,
)
from app.config import Settings
from app.database.session import dispose_engines
from app.main import create_app
from app.models.entities import Base, Document, DocumentChunk
from app.services import embedding_service, llm_service, retrieval_service
from app.services.llm_service import LLMServiceError
from app.utils.auth import AuthenticatedUser, get_current_user


def _unit_vector(seed_index: int = 0) -> list[float]:
    vec = [0.01] * 384
    vec[seed_index % 384] = 0.95
    return vec


def _patch_query_embedding(monkeypatch) -> None:
    monkeypatch.setattr(embedding_service, "generate_query_embedding", lambda *args, **kwargs: _unit_vector(0))
    monkeypatch.setattr(retrieval_service, "generate_query_embedding", lambda *args, **kwargs: _unit_vector(0))


def _seed_multi_docs(db, user_id: UUID):
    doc1 = Document(
        user_id=user_id,
        title="Transformer Architectures Survey",
        original_filename="transformers_survey.pdf",
        file_type="pdf",
        processing_status="completed",
        total_pages=10,
    )
    doc2 = Document(
        user_id=user_id,
        title="CNN Vision Benchmarks",
        original_filename="cnn_benchmarks.txt",
        file_type="txt",
        processing_status="completed",
        total_pages=None,
    )
    db.add_all([doc1, doc2])
    db.flush()

    chunks = [
        DocumentChunk(
            document_id=doc1.id,
            user_id=user_id,
            chunk_index=0,
            page_number=2,
            content=(
                "Transformer architectures rely on multi-head self-attention to capture long-range "
                "dependencies across sequences and image patches, scaling well on large datasets."
            ),
            embedding=_unit_vector(0),
        ),
        DocumentChunk(
            document_id=doc1.id,
            user_id=user_id,
            chunk_index=1,
            page_number=5,
            content=(
                "A key limitation of Transformers is quadratic attention complexity with sequence length, "
                "requiring substantial pretraining data or strong regularization."
            ),
            embedding=_unit_vector(1),
        ),
        DocumentChunk(
            document_id=doc2.id,
            user_id=user_id,
            chunk_index=0,
            page_number=None,
            content=(
                "Convolutional neural networks (CNNs) use inductive spatial bias and local receptive fields, "
                "making them data-efficient and fast for small to medium image classification benchmarks."
            ),
            embedding=_unit_vector(2),
        ),
    ]
    db.add_all(chunks)
    db.commit()
    return doc1, doc2, chunks


def _setup_test_app(tmp_path: Path, db_name: str, user: AuthenticatedUser):
    db_path = tmp_path / db_name
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    settings = Settings(
        DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
        SUPABASE_URL="https://demo.supabase.co",
        SUPABASE_SERVICE_ROLE_KEY="key",
        OPENROUTER_API_KEY="test-key",
        RETRIEVAL_MIN_SEMANTIC_SCORE=0.0,
        AGENT_MAX_ITERATIONS=3,
        AGENT_MAX_TOOL_CALLS=10,
    )
    app = create_app(settings)
    current_user_holder = {"user": user}
    app.dependency_overrides[get_current_user] = lambda: current_user_holder["user"]
    return engine, SessionLocal, settings, app, current_user_holder


def test_phase6_agent_endpoints_require_auth(tmp_path: Path) -> None:
    db_path = tmp_path / "phase6_auth.db"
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
    sid = str(uuid4())

    assert client.post("/api/v1/agent/research", json={"query": "Compare transformers and CNNs"}).status_code == 401
    assert client.post("/api/v1/agent/research/stream", json={"query": "Compare transformers"}).status_code == 401
    assert client.get("/api/v1/agent/sessions").status_code == 401
    assert client.get(f"/api/v1/agent/sessions/{sid}").status_code == 401
    assert client.post(f"/api/v1/agent/sessions/{sid}/continue", json={"query": "Follow up"}).status_code == 401
    assert client.get(f"/api/v1/agent/sessions/{sid}/status").status_code == 401
    assert client.delete(f"/api/v1/agent/sessions/{sid}").status_code == 401

    engine.dispose()
    dispose_engines()


def test_agent_tools_permission_validation_and_budget(tmp_path: Path, monkeypatch) -> None:
    user_a = AuthenticatedUser(id=uuid4(), email="a@example.com")
    user_b = AuthenticatedUser(id=uuid4(), email="b@example.com")
    engine, SessionLocal, settings, _, _ = _setup_test_app(tmp_path, "tools.db", user_a)

    with SessionLocal() as db:
        doc_a, _, _ = _seed_multi_docs(db, user_a.id)
        doc_b, _, _ = _seed_multi_docs(db, user_b.id)

        _patch_query_embedding(monkeypatch)

        ctx = AgentToolContext(
            db=db,
            user=user_a,
            settings=settings,
            allowed_document_ids=[doc_a.id],
            max_tool_calls=2,
        )

        # Reject arbitrary unapproved tool
        with pytest.raises(AgentToolPermissionError):
            execute_agent_tool(ctx, "run_python_code", {"code": "import os"})

        # Block cross-user or out-of-scope document access
        with pytest.raises(AgentToolPermissionError):
            execute_agent_tool(ctx, "semantic_search", {"query": "attention", "document_id": str(doc_b.id)})

        # Valid hybrid_search returns user-owned chunks
        ev1, _, rec1 = execute_agent_tool(ctx, "hybrid_search", {"query": "self-attention transformers"})
        assert rec1.status == "success"
        assert len(ev1) >= 1
        assert all(item["document_id"] == str(doc_a.id) for item in ev1)

        # Second tool call succeeds and hits limit of 2
        _, _, rec2 = execute_agent_tool(ctx, "get_document_details", {"document_id": str(doc_a.id)})
        assert rec2.status == "success"

        # Third call is safely blocked by budget without raising unhandled exception
        ev3, _, rec3 = execute_agent_tool(ctx, "keyword_search", {"query": "CNN"})
        assert rec3.status == "blocked"
        assert ev3 == []

    engine.dispose()
    dispose_engines()


def test_langgraph_multi_doc_flow_dedup_and_citation_validation(tmp_path: Path, monkeypatch) -> None:
    user_a = AuthenticatedUser(id=uuid4(), email="researcher@example.com")
    engine, SessionLocal, settings, app, _ = _setup_test_app(tmp_path, "workflow.db", user_a)

    with SessionLocal() as db:
        doc1, doc2, chunks = _seed_multi_docs(db, user_a.id)
        doc_ids = [str(doc1.id), str(doc2.id)]
        valid_chunk_ids = {str(c.id) for c in chunks}

    _patch_query_embedding(monkeypatch)

    def _fake_structured(messages, schema_cls, settings, http_client=None, temperature=0.15, max_tokens=None):
        name = schema_cls.__name__
        if name == "_QueryUnderstandingOutput":
            return (
                schema_cls(
                    research_objective="Compare Transformer and CNN vision trade-offs",
                    key_concepts=["self-attention", "inductive bias", "dataset size"],
                    expected_output="Comparative cited report",
                    requires_multi_step=True,
                ),
                "mock/llama-model",
            )
        if name == "_ResearchPlanOutput":
            return (
                schema_cls(
                    steps=[
                        {
                            "step_number": 1,
                            "title": "Retrieve Transformer evidence",
                            "description": "Gather self-attention and scaling evidence",
                            "tool_hint": "hybrid_search",
                            "search_query": "self-attention sequence dependencies",
                        },
                        {
                            "step_number": 2,
                            "title": "Retrieve CNN evidence",
                            "description": "Gather spatial bias and latency findings",
                            "tool_hint": "semantic_search",
                            "search_query": "CNN local receptive fields benchmarks",
                        },
                    ]
                ),
                "mock/llama-model",
            )
        if name == "_EvidenceEvaluationOutput":
            return (
                schema_cls(
                    sufficient=True,
                    reasoning="Both documents yielded direct architectural evidence.",
                    contradictions=[],
                    missing_information=[],
                    answered_steps=[1, 2],
                    unanswered_steps=[],
                ),
                "mock/llama-model",
            )
        if name == "_AgentReportLLMOutput":
            # Intentionally include fabricated source 99 to test citation_validation rejection!
            return (
                schema_cls(
                    executive_summary="Transformers scale on large data [Source 1], whereas CNNs excel on smaller benchmarks [Source 2].",
                    research_objective="Compare Transformer and CNN architectures",
                    research_methodology="Multi-document hybrid + semantic search across 2 uploaded files.",
                    major_findings=[
                        {
                            "finding": "Transformers capture long-range dependencies via self-attention [Source 1].",
                            "agreement_type": "corroborated",
                            "supporting_sources": [1, 99],
                        }
                    ],
                    comparative_analysis=[
                        {
                            "dimension": "Inductive Bias",
                            "comparisons": {
                                "Transformer Architectures Survey": "Minimal spatial bias [Source 1]",
                                "CNN Vision Benchmarks": "Strong local spatial bias [Source 2]",
                            },
                        }
                    ],
                    supporting_evidence=["Self-attention scales with large datasets [Source 1]."],
                    contradictions_and_limitations=["Quadratic attention cost [Source 1]."],
                    unavailable_information=[],
                    conclusion="Choice depends on dataset scale and latency budget [Source 1].",
                    cited_sources=[1, 2, 99],
                ),
                "mock/llama-model",
            )
        raise AssertionError(f"Unexpected schema {name}")

    monkeypatch.setattr(llm_service, "generate_structured_json", _fake_structured)

    client = TestClient(app)
    resp = client.post(
        "/api/v1/agent/research",
        json={
            "query": "Compare Transformer and CNN vision approaches across my documents",
            "document_ids": doc_ids,
        },
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["status"] == "completed"
    assert len(data["turns"]) == 1
    turn = data["turns"][0]

    # Verify full graph sequence ran without extra loop
    assert turn["metrics"]["nodes_executed"] == [
        "query_understanding",
        "research_planning",
        "research_retrieval",
        "evidence_evaluation",
        "report_generation",
        "citation_validation",
    ]
    assert turn["metrics"]["iteration_count"] == 1

    # Evidence chunks must be deduplicated by chunk_id
    chunk_ids_in_evidence = [e["chunk_id"] for e in turn["evidence"]]
    assert len(chunk_ids_in_evidence) == len(set(chunk_ids_in_evidence))
    assert all(cid in valid_chunk_ids for cid in chunk_ids_in_evidence)

    # Fabricated citation 99 must be rejected while valid citations (including missing page_number) remain
    report = turn["report"]
    assert report["rejected_citations_count"] >= 1
    cited_nums = {c["source_number"] for c in report["validated_citations"]}
    assert 99 not in cited_nums
    assert 1 in cited_nums
    assert any(c["page_number"] is None for c in turn["evidence"])

    engine.dispose()
    dispose_engines()


def test_conditional_refinement_loop_and_max_iterations_enforcement(tmp_path: Path, monkeypatch) -> None:
    user_a = AuthenticatedUser(id=uuid4(), email="loop@example.com")
    engine, SessionLocal, _, app, _ = _setup_test_app(tmp_path, "loop.db", user_a)

    with SessionLocal() as db:
        _seed_multi_docs(db, user_a.id)

    _patch_query_embedding(monkeypatch)

    eval_calls = {"count": 0}

    def _always_insufficient(messages, schema_cls, settings, http_client=None, temperature=0.15, max_tokens=None):
        name = schema_cls.__name__
        if name == "_QueryUnderstandingOutput":
            return schema_cls(research_objective="Evaluate quantum hardware support", key_concepts=["quantum"]), "mock"
        if name == "_ResearchPlanOutput":
            return (
                schema_cls(
                    steps=[
                        {
                            "step_number": 1,
                            "title": "Search quantum results",
                            "description": "Search for quantum metrics",
                            "tool_hint": "hybrid_search",
                            "search_query": "quantum",
                        }
                    ]
                ),
                "mock",
            )
        if name == "_EvidenceEvaluationOutput":
            eval_calls["count"] += 1
            return (
                schema_cls(
                    sufficient=False,
                    reasoning="Retrieved AI papers do not mention quantum hardware.",
                    missing_information=["quantum hardware benchmarks"],
                    unanswered_steps=[1],
                ),
                "mock",
            )
        if name == "_RefinementQueriesOutput":
            return (
                schema_cls(
                    refined_queries=[
                        {"tool_name": "keyword_search", "query": f"quantum hardware pass {eval_calls['count']}"}
                    ]
                ),
                "mock",
            )
        if name == "_AgentReportLLMOutput":
            return (
                schema_cls(
                    executive_summary="No quantum hardware findings were present in the documents.",
                    research_objective="Evaluate quantum hardware support",
                    unavailable_information=["quantum hardware benchmarks"],
                    conclusion="Insufficient evidence in the uploaded knowledge base.",
                    cited_sources=[1],
                ),
                "mock",
            )
        raise AssertionError(name)

    monkeypatch.setattr(llm_service, "generate_structured_json", _always_insufficient)

    client = TestClient(app)
    resp = client.post(
        "/api/v1/agent/research",
        json={"query": "Summarize quantum hardware benchmarks", "max_iterations": 2},
    )
    assert resp.status_code == 201
    turn = resp.json()["turns"][0]

    assert turn["metrics"]["iteration_count"] == 2
    assert eval_calls["count"] == 2
    assert "research_refinement" in turn["metrics"]["nodes_executed"]
    assert turn["metrics"]["status"] == "insufficient_evidence"
    assert turn["report"]["evidence_sufficient"] is False

    engine.dispose()
    dispose_engines()


def test_session_persistence_continuation_isolation_sse_and_failures(tmp_path: Path, monkeypatch) -> None:
    user_a = AuthenticatedUser(id=uuid4(), email="owner@example.com")
    user_b = AuthenticatedUser(id=uuid4(), email="other@example.com")
    engine, SessionLocal, _, app, user_holder = _setup_test_app(tmp_path, "sessions.db", user_a)

    with SessionLocal() as db:
        _seed_multi_docs(db, user_a.id)

    _patch_query_embedding(monkeypatch)

    mode = {"behavior": "malformed_once"}

    def _dynamic_llm(messages, schema_cls, settings, http_client=None, temperature=0.15, max_tokens=None):
        if mode["behavior"] == "outage":
            raise LLMServiceError("OpenRouter rate limit reached.", status_code=429)
        if mode["behavior"] == "malformed_once" and schema_cls.__name__ == "_QueryUnderstandingOutput":
            # Verify recovery from invalid JSON in understanding node
            raise LLMServiceError("The AI model returned invalid JSON.", status_code=502)

        name = schema_cls.__name__
        if name == "_QueryUnderstandingOutput":
            return schema_cls(research_objective="Follow-up objective", key_concepts=["CNN"]), "mock"
        if name == "_ResearchPlanOutput":
            return (
                schema_cls(
                    steps=[
                        {
                            "step_number": 1,
                            "title": "Search",
                            "description": "Search evidence",
                            "tool_hint": "hybrid_search",
                            "search_query": "CNN transformer",
                        }
                    ]
                ),
                "mock",
            )
        if name == "_EvidenceEvaluationOutput":
            return schema_cls(sufficient=True, reasoning="Sufficient."), "mock"
        if name == "_AgentReportLLMOutput":
            return (
                schema_cls(
                    executive_summary="Grounded synthesis [Source 1].",
                    conclusion="Verified conclusion [Source 1].",
                    cited_sources=[1],
                ),
                "mock",
            )
        raise AssertionError(name)

    monkeypatch.setattr(llm_service, "generate_structured_json", _dynamic_llm)

    client = TestClient(app)

    # 1. SSE stream test with malformed JSON recovery on Turn 1
    sse_resp = client.post(
        "/api/v1/agent/research/stream",
        json={"query": "Compare self-attention and CNN speed"},
    )
    assert sse_resp.status_code == 200
    assert "text/event-stream" in sse_resp.headers["content-type"]
    assert "event: progress" in sse_resp.text
    assert "event: complete" in sse_resp.text

    # List sessions and check Turn 1 persisted + malformed error captured safely
    list_resp = client.get("/api/v1/agent/sessions")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1
    session_id = list_resp.json()["items"][0]["session_id"]

    status_resp = client.get(f"/api/v1/agent/sessions/{session_id}/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["status"] == "completed"

    # 2. Continue session cleanly (Turn 2)
    mode["behavior"] = "normal"
    cont_resp = client.post(
        f"/api/v1/agent/sessions/{session_id}/continue",
        json={"query": "Which works better on small datasets?"},
    )
    assert cont_resp.status_code == 200
    assert len(cont_resp.json()["turns"]) == 2

    # 3. Cross-user isolation checks (user_b cannot access user_a's session)
    user_holder["user"] = user_b
    assert client.get(f"/api/v1/agent/sessions/{session_id}").status_code == 404
    assert client.get(f"/api/v1/agent/sessions/{session_id}/status").status_code == 404
    assert client.post(f"/api/v1/agent/sessions/{session_id}/continue", json={"query": "Steal"}).status_code == 404
    assert client.delete(f"/api/v1/agent/sessions/{session_id}").status_code == 404

    # Empty knowledge base for user_b yields explicit insufficient_evidence report without fabricated citations
    empty_resp = client.post(
        "/api/v1/agent/research",
        json={"query": "Summarize my research documents"},
    )
    assert empty_resp.status_code == 201
    empty_turn = empty_resp.json()["turns"][0]
    assert empty_turn["metrics"]["status"] == "insufficient_evidence"
    assert empty_turn["report"]["evidence_sufficient"] is False
    assert empty_turn["report"]["validated_citations"] == []

    # 4. OpenRouter HTTP 429 outage persists failed status and returns 429 cleanly
    user_holder["user"] = user_a
    mode["behavior"] = "outage"
    fail_resp = client.post(
        f"/api/v1/agent/sessions/{session_id}/continue",
        json={"query": "Trigger rate limit"},
    )
    assert fail_resp.status_code == 429
    failed_status = client.get(f"/api/v1/agent/sessions/{session_id}/status")
    assert failed_status.status_code == 200
    assert failed_status.json()["status"] == "failed"

    # Delete session works for owner
    del_resp = client.delete(f"/api/v1/agent/sessions/{session_id}")
    assert del_resp.status_code == 200

    engine.dispose()
    dispose_engines()


def test_live_supabase_phase6_langgraph_agent_and_insufficient_evidence() -> None:
    """Safe live integration verification against configured Supabase PostgreSQL + OpenRouter."""
    from fastapi import HTTPException
    from sqlalchemy import text
    from sqlalchemy.orm import Session

    from app.database.session import get_engine
    from app.models.entities import StudyMaterial
    from app.schemas.agent import AgentContinueRequest, AgentResearchRequest
    from app.services import agent_service

    settings = Settings()
    if not settings.is_database_configured or not settings.is_llm_configured:
        pytest.skip("Live DATABASE_URL or LLM provider credentials not configured.")

    engine = get_engine(settings)
    pre_existing_ids: set[UUID] = set()
    try:
        with Session(bind=engine) as db:
            pre_existing_ids = {
                r[0]
                for r in db.execute(
                    text("SELECT id FROM public.study_materials WHERE material_type = 'agent_session'")
                ).fetchall()
            }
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
            chunk_rows = db.execute(
                text("SELECT id FROM public.document_chunks WHERE document_id = :doc_id AND user_id = :user_id"),
                {"doc_id": doc_id, "user_id": user_id},
            ).fetchall()
            valid_chunk_ids = {r[0] for r in chunk_rows}

            owner = AuthenticatedUser(id=user_id, email=None, role="authenticated")
            other_user = AuthenticatedUser(id=uuid4(), email=None, role="authenticated")

            # 1. Real multi-step research session on live processed document
            session = agent_service.start_research_session(
                db=db,
                user=owner,
                payload=AgentResearchRequest(
                    query="Summarize the main topics, methodology or structure, and key takeaways from this document.",
                    scope_type="document",
                    scope_id=doc_id,
                    document_ids=[doc_id],
                    max_iterations=2,
                ),
                settings=settings,
            )
            assert len(session.turns) == 1
            turn1 = session.turns[0]
            assert turn1.plan
            assert turn1.evidence
            assert turn1.report is not None
            assert turn1.report.executive_summary.strip()
            assert "query_understanding" in turn1.metrics.nodes_executed
            assert "citation_validation" in turn1.metrics.nodes_executed
            assert turn1.report.validated_citations
            for cit in turn1.report.validated_citations:
                assert cit.document_id == doc_id
                assert cit.filename == filename
                assert cit.chunk_id in valid_chunk_ids

            # 2. Session status & follow-up continuation on live Supabase
            status_snap = agent_service.get_session_status(db=db, user=owner, session_id=session.session_id)
            assert status_snap.session_id == session.session_id

            continued = agent_service.continue_research_session(
                db=db,
                user=owner,
                session_id=session.session_id,
                payload=AgentContinueRequest(
                    query="What limitations, gaps, or practical conclusions are supported in it?",
                    max_iterations=1,
                ),
                settings=settings,
            )
            assert len(continued.turns) == 2

            # 3. Cross-user isolation on live session
            with pytest.raises(HTTPException) as exc_info:
                agent_service.get_session(db=db, user=other_user, session_id=session.session_id)
            assert exc_info.value.status_code == 404

            # 4. Empty-scope insufficient evidence detection under real Supabase FK/RLS owner
            empty_doc = Document(
                user_id=owner.id,
                title="__phase6_empty_test_doc__",
                original_filename="phase6_empty_test.txt",
                file_type="txt",
                processing_status="completed",
            )
            db.add(empty_doc)
            db.commit()
            db.refresh(empty_doc)
            temp_doc_id = empty_doc.id

            empty_session = agent_service.start_research_session(
                db=db,
                user=owner,
                payload=AgentResearchRequest(
                    query="Compare transformer and CNN training complexity",
                    scope_type="document",
                    scope_id=temp_doc_id,
                    document_ids=[temp_doc_id],
                    max_iterations=1,
                ),
                settings=settings,
            )
            assert empty_session.status == "insufficient_evidence"
            assert empty_session.turns[0].report is not None
            assert empty_session.turns[0].report.evidence_sufficient is False
            assert empty_session.turns[0].report.validated_citations == []
    finally:
        with Session(bind=engine) as cleanup_db:
            rows = cleanup_db.execute(
                text("SELECT id FROM public.study_materials WHERE material_type = 'agent_session'")
            ).fetchall()
            for (sid,) in rows:
                if sid not in pre_existing_ids:
                    rec = cleanup_db.get(StudyMaterial, sid)
                    if rec is not None:
                        cleanup_db.delete(rec)
            temp_docs = cleanup_db.execute(
                text("SELECT id FROM public.documents WHERE original_filename = 'phase6_empty_test.txt'")
            ).fetchall()
            for (tdid,) in temp_docs:
                drec = cleanup_db.get(Document, tdid)
                if drec is not None:
                    cleanup_db.delete(drec)
            cleanup_db.commit()
        dispose_engines()

