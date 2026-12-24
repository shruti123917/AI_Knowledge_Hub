"""Comprehensive mocked tests for the upgraded intelligent LangGraph Research Agent."""

import json
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.agents import nodes
from app.agents.tools import AgentToolContext
from app.config import Settings
from app.database.session import dispose_engines
from app.main import create_app
from app.models.entities import Base, Document, DocumentChunk
from app.services import comparison_service, embedding_service, llm_service, summarization_service
from app.services.llm_service import LLMServiceError
from app.utils.auth import AuthenticatedUser, get_current_user


class _DeterministicEncoder:
    def encode(self, texts, **kwargs):
        vecs = []
        for text in texts:
            lower = (text or "").lower()
            v = [0.0] * 384
            v[0] = 1.0 if "transformer" in lower else 0.1
            v[1] = 1.0 if "cnn" in lower else 0.1
            v[2] = 1.0 if "latency" in lower or "speed" in lower else 0.1
            v[3] = 1.0 if "dataset" in lower else 0.1
            vecs.append(v)
        return vecs


def _seed_docs(db, user_id):
    enc = _DeterministicEncoder()
    doc1 = Document(
        user_id=user_id,
        title="Transformer Survey",
        original_filename="transformer_survey.pdf",
        file_type="pdf",
        processing_status="completed",
        total_pages=10,
    )
    doc2 = Document(
        user_id=user_id,
        title="CNN Benchmarks",
        original_filename="cnn_benchmarks.pdf",
        file_type="pdf",
        processing_status="completed",
        total_pages=8,
    )
    db.add_all([doc1, doc2])
    db.flush()

    chunks = [
        DocumentChunk(
            document_id=doc1.id,
            user_id=user_id,
            chunk_index=0,
            page_number=2,
            content="Transformer models achieve high accuracy on large datasets using self-attention.",
            embedding=enc.encode(["transformer large dataset"])[0],
        ),
        DocumentChunk(
            document_id=doc1.id,
            user_id=user_id,
            chunk_index=1,
            page_number=5,
            content="Self-attention latency grows quadratically with sequence length.",
            embedding=enc.encode(["transformer latency"])[0],
        ),
        DocumentChunk(
            document_id=doc2.id,
            user_id=user_id,
            chunk_index=0,
            page_number=1,
            content="CNN models deliver lower inference latency on small image datasets.",
            embedding=enc.encode(["cnn latency small dataset"])[0],
        ),
        DocumentChunk(
            document_id=doc2.id,
            user_id=user_id,
            chunk_index=1,
            page_number=4,
            content="CNN accuracy trails transformers on web-scale datasets, conflicting with older claims.",
            embedding=enc.encode(["cnn transformer dataset"])[0],
        ),
    ]
    db.add_all(chunks)
    db.commit()
    return doc1, doc2, chunks


def _setup_app(tmp_path: Path, db_name: str, user: AuthenticatedUser):
    db_path = tmp_path / db_name
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    settings = Settings(
        _env_file=None,
        DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
        SUPABASE_URL="https://demo.supabase.co",
        SUPABASE_SERVICE_ROLE_KEY="test-service-key",
        LLM_PROVIDER="groq",
        GROQ_API_KEY="gsk-test-key",
        GROQ_MODEL="llama-3.3-70b-versatile",
        RETRIEVAL_MIN_SEMANTIC_SCORE=0.0,
        AGENT_MAX_ITERATIONS=3,
        AGENT_MAX_TOOL_CALLS=12,
    )
    app = create_app(settings)
    holder = {"user": user}
    app.dependency_overrides[get_current_user] = lambda: holder["user"]
    return engine, SessionLocal, settings, app, holder


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for frame in raw_text.split("\n\n"):
        if not frame.strip():
            continue
        event_name = "message"
        data_raw = ""
        for line in frame.split("\n"):
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_raw += line[5:].strip()
        if data_raw:
            events.append((event_name, json.loads(data_raw)))
    return events


def test_simple_query_uses_minimal_plan_and_avoids_extra_tools(tmp_path: Path, monkeypatch) -> None:
    user = AuthenticatedUser(id=uuid4(), email="simple@example.com")
    engine, SessionLocal, _, app, _ = _setup_app(tmp_path, "simple.db", user)
    with SessionLocal() as db:
        _seed_docs(db, user.id)
    monkeypatch.setattr(embedding_service, "get_embedding_model", lambda s: _DeterministicEncoder())

    def _mock_llm(messages, schema_cls, settings, **kwargs):
        name = schema_cls.__name__
        if name == "_QueryUnderstandingOutput":
            return (
                schema_cls(
                    research_objective="Define self-attention latency scaling",
                    complexity="simple",
                    requires_multi_step=False,
                    subquestions=["How does self-attention latency scale?"],
                    key_concepts=["self-attention", "latency"],
                ),
                "llama-3.3-70b-versatile",
            )
        if name == "_ResearchPlanOutput":
            # Even if LLM proposes 3 steps, simple complexity caps plan to <=2 and initial tasks to 1
            return (
                schema_cls(
                    steps=[
                        {"step_number": 1, "title": "Direct lookup", "description": "Find latency formula", "tool_hint": "hybrid_search", "search_query": "self-attention latency"},
                        {"step_number": 2, "title": "Extra", "description": "Extra step", "tool_hint": "semantic_search", "search_query": "extra"},
                        {"step_number": 3, "title": "Extra 2", "description": "Extra step 2", "tool_hint": "keyword_search", "search_query": "extra2"},
                    ]
                ),
                "llama-3.3-70b-versatile",
            )
        if name == "_EvidenceEvaluationOutput":
            return schema_cls(sufficient=True, reasoning="Direct excerpt answers the question.", answered_steps=[1]), "llama-3.3-70b-versatile"
        if name == "_AgentReportLLMOutput":
            return (
                schema_cls(
                    executive_summary="Self-attention latency grows quadratically with sequence length [Source 1].",
                    subquestions_addressed=["How does self-attention latency scale?"],
                    facts_and_observations=["Latency grows quadratically [Source 1]."],
                    conclusion="Quadratic scaling applies to self-attention [Source 1].",
                    cited_sources=[1],
                ),
                "llama-3.3-70b-versatile",
            )
        raise AssertionError(name)

    monkeypatch.setattr(llm_service, "generate_structured_json", _mock_llm)

    client = TestClient(app)
    resp = client.post("/api/v1/agent/research", json={"query": "How does self-attention latency scale?"})
    assert resp.status_code == 201
    turn = resp.json()["turns"][0]

    assert turn["complexity"] == "simple"
    assert turn["requires_multi_step"] is False
    assert len(turn["plan"]) <= 2
    assert turn["metrics"]["tool_calls_count"] == 1
    assert turn["metrics"]["iteration_count"] == 1
    assert turn["report"]["facts_and_observations"] == ["Latency grows quadratically [Source 1]."]

    engine.dispose()
    dispose_engines()


def test_complex_query_executes_all_tool_types_and_records_real_tool_notes(tmp_path: Path, monkeypatch) -> None:
    user = AuthenticatedUser(id=uuid4(), email="complex@example.com")
    engine, SessionLocal, _, app, _ = _setup_app(tmp_path, "complex.db", user)
    with SessionLocal() as db:
        doc1, doc2, _ = _seed_docs(db, user.id)
        doc1_id, doc2_id = str(doc1.id), str(doc2.id)

    monkeypatch.setattr(embedding_service, "get_embedding_model", lambda s: _DeterministicEncoder())

    # Stub summarize_documents and compare_documents to return typed responses without extra LLM calls
    from datetime import datetime, timezone
    from app.schemas.intelligence import ComparisonObservation, ComparisonResponse, MissingInfoSummary, SummaryResponse

    monkeypatch.setattr(
        summarization_service,
        "summarize_documents",
        lambda **kwargs: SummaryResponse(
            id=uuid4(),
            summary_type="short",
            document_ids=[doc1.id],
            document_titles=["Transformer Survey"],
            overview="Survey of self-attention scaling and dataset needs.",
            main_topics=["Self-attention", "Scaling"],
            important_findings=["Quadratic latency cost"],
            model_used="mock",
            created_at=datetime.now(timezone.utc),
        ),
    )
    monkeypatch.setattr(
        comparison_service,
        "compare_documents",
        lambda **kwargs: ComparisonResponse(
            id=uuid4(),
            document_ids=[doc1.id, doc2.id],
            document_titles=["Transformer Survey", "CNN Benchmarks"],
            overview="Comparison of transformer and CNN latency and datasets.",
            similarities=[],
            differences=[ComparisonObservation(point="Latency profile", details="CNNs faster on small inputs")],
            conflicting_information=[ComparisonObservation(point="Small dataset accuracy", details="Reports disagree")],
            missing_information=MissingInfoSummary(),
            final_summary="CNNs favor small-dataset latency while Transformers lead at scale.",
            model_used="mock",
            created_at=datetime.now(timezone.utc),
        ),
    )

    def _mock_llm(messages, schema_cls, settings, **kwargs):
        name = schema_cls.__name__
        if name == "_QueryUnderstandingOutput":
            return (
                schema_cls(
                    research_objective="Compare Transformer and CNN papers across inventory, summary, and differences",
                    complexity="complex",
                    requires_multi_step=True,
                    subquestions=["Which documents are available?", "How do latency and accuracy compare?"],
                    key_concepts=["transformer", "cnn", "latency", "dataset"],
                ),
                "llama-3.3-70b-versatile",
            )
        if name == "_ResearchPlanOutput":
            return (
                schema_cls(
                    steps=[
                        {"step_number": 1, "title": "Inspect inventory", "description": "List docs", "tool_hint": "get_document_details"},
                        {"step_number": 2, "title": "Summarize survey", "description": "Overview", "tool_hint": "summarize_document", "target_document_id": doc1_id},
                        {"step_number": 3, "title": "Compare papers", "description": "Contrast latency", "tool_hint": "compare_documents"},
                        {"step_number": 4, "title": "Retrieve excerpts", "description": "Verify quotes", "tool_hint": "hybrid_search", "search_query": "transformer cnn latency"},
                    ]
                ),
                "llama-3.3-70b-versatile",
            )
        if name == "_EvidenceEvaluationOutput":
            return (
                schema_cls(
                    sufficient=True,
                    reasoning="All four planned steps completed with tool outputs and citations.",
                    contradictions=["Conflicting claims about small-dataset accuracy."],
                    answered_steps=[1, 2, 3, 4],
                ),
                "llama-3.3-70b-versatile",
            )
        if name == "_AgentReportLLMOutput":
            # Verify tool outputs actually reached synthesis prompt!
            prompt = messages[-1]["content"]
            assert "<tool_outputs>" in prompt
            assert "Document Comparison (Transformer Survey vs CNN Benchmarks)" in prompt
            assert "Document Summary (Transformer Survey)" in prompt
            return (
                schema_cls(
                    executive_summary="Transformers excel at scale while CNNs reduce latency [Source 1].",
                    research_methodology="Executed metadata inspection, summarization, comparison, and hybrid search.",
                    major_findings=[
                        {
                            "finding": "Transformers scale on large datasets [Source 1].",
                            "agreement_type": "corroborated",  # Test downgrade when only 1 doc supports!
                            "evidence_type": "fact",
                            "supporting_sources": [1],
                        },
                        {
                            "finding": "Unverified claim with no sources.",
                            "agreement_type": "single_source",
                            "evidence_type": "interpretation",
                            "supporting_sources": [],
                        },
                    ],
                    contradictions=["Small dataset claims conflict [Source 1]."],
                    research_gaps=["No edge-device benchmarks reported."],
                    limitations=["Only two papers were available in scope."],
                    comparative_analysis=[
                        {
                            "dimension": "Dataset Scale",
                            "comparisons": {"Transformer Survey": "Large datasets [Source 1]", "CNN Benchmarks": "Invalid ref [Source 88]"},
                        }
                    ],
                    conclusion="Select based on dataset scale and latency constraints [Source 1].",
                    cited_sources=[1],
                ),
                "llama-3.3-70b-versatile",
            )
        raise AssertionError(name)

    monkeypatch.setattr(llm_service, "generate_structured_json", _mock_llm)

    client = TestClient(app)
    resp = client.post(
        "/api/v1/agent/research",
        json={"query": "Compare Transformer and CNN papers thoroughly", "document_ids": [doc1_id, doc2_id]},
    )
    assert resp.status_code == 201
    turn = resp.json()["turns"][0]

    executed_tools = {tc["tool_name"] for tc in turn["tool_calls"]}
    assert "get_document_details" in executed_tools
    assert "summarize_document" in executed_tools
    assert "compare_documents" in executed_tools
    assert "hybrid_search" in executed_tools
    assert len(turn["tool_notes"]) >= 3

    # Verify strict citation validation, single-doc downgrade, unsupported claim flagging, and comparative scan
    report = turn["report"]
    assert report["rejected_citations_count"] >= 1  # [Source 88] inside comparative table rejected!
    assert report["contradictions"] == ["Small dataset claims conflict [Source 1]."]
    assert report["research_gaps"] == ["No edge-device benchmarks reported."]
    assert report["limitations"] == ["Only two papers were available in scope."]

    # Finding 1: downgraded from corroborated to single_source if only 1 distinct doc supported Source 1
    assert report["major_findings"][0]["agreement_type"] == "single_source"
    assert "Downgraded" in report["major_findings"][0]["validation_note"]
    # Finding 2: flagged as unsupported
    assert report["major_findings"][1]["is_supported"] is False
    assert any("Unverified claim" in c for c in report["unsupported_claims_removed"])

    engine.dispose()
    dispose_engines()


def test_refinement_stops_on_no_new_evidence_streak_and_updates_plan_steps() -> None:
    assert nodes.should_continue_research(
        {
            "available_documents": [{"document_id": "d1"}],
            "relevance_evaluation": {"sufficient": False},
            "iteration_count": 1,
            "max_iterations": 5,
            "no_new_evidence_streak": 2,
        }
    ) == "report_generation"

    assert nodes.should_continue_research(
        {
            "available_documents": [{"document_id": "d1"}],
            "relevance_evaluation": {"sufficient": False},
            "iteration_count": 1,
            "max_iterations": 5,
            "tool_budget_exhausted": True,
        }
    ) == "report_generation"

    assert nodes.should_continue_research(
        {
            "available_documents": [{"document_id": "d1"}],
            "relevance_evaluation": {"sufficient": False},
            "iteration_count": 1,
            "max_iterations": 3,
            "no_new_evidence_streak": 0,
            "report_only": True,
        }
    ) == "report_generation"


def test_conversational_continuation_report_only_and_enriched_sse(tmp_path: Path, monkeypatch) -> None:
    user = AuthenticatedUser(id=uuid4(), email="conv@example.com")
    engine, SessionLocal, _, app, _ = _setup_app(tmp_path, "conv.db", user)
    with SessionLocal() as db:
        _seed_docs(db, user.id)
    monkeypatch.setattr(embedding_service, "get_embedding_model", lambda s: _DeterministicEncoder())

    mode = {"behavior": "normal"}
    captured_prompts: list[str] = []

    def _mock_llm(messages, schema_cls, settings, **kwargs):
        if mode["behavior"] == "outage":
            raise LLMServiceError("Groq rate limit reached.", status_code=429)
        name = schema_cls.__name__
        if name == "_QueryUnderstandingOutput":
            captured_prompts.append(messages[-1]["content"])
            return (
                schema_cls(
                    research_objective="Compare Transformer and CNN latency",
                    complexity="moderate",
                    subquestions=["Which is faster on small datasets?"],
                    key_concepts=["transformer", "cnn", "latency"],
                ),
                "llama-3.3-70b-versatile",
            )
        if name == "_ResearchPlanOutput":
            return (
                schema_cls(
                    steps=[
                        {"step_number": 1, "title": "Search latency", "description": "Find latency evidence", "tool_hint": "hybrid_search", "search_query": "transformer cnn latency"}
                    ]
                ),
                "llama-3.3-70b-versatile",
            )
        if name == "_EvidenceEvaluationOutput":
            return schema_cls(sufficient=True, reasoning="Found latency evidence.", answered_steps=[1]), "llama-3.3-70b-versatile"
        if name == "_AgentReportLLMOutput":
            captured_prompts.append(messages[-1]["content"])
            return (
                schema_cls(
                    executive_summary="CNNs have lower latency on small datasets [Source 1].",
                    major_findings=[{"finding": "CNNs are faster on small data [Source 1].", "agreement_type": "single_source", "evidence_type": "fact", "supporting_sources": [1]}],
                    contradictions=["No consensus on mid-size datasets."],
                    research_gaps=["Edge TPU numbers missing."],
                    conclusion="CNNs favor lower latency [Source 1].",
                    cited_sources=[1],
                ),
                "llama-3.3-70b-versatile",
            )
        raise AssertionError(name)

    monkeypatch.setattr(llm_service, "generate_structured_json", _mock_llm)

    client = TestClient(app)

    # 1. Stream Turn 1 and inspect enriched SSE progress events
    sse_resp = client.post(
        "/api/v1/agent/research/stream",
        json={"query": "Compare Transformer and CNN latency"},
    )
    assert sse_resp.status_code == 200
    events = _parse_sse(sse_resp.text)
    progress_events = [data for name, data in events if name == "progress"]
    complete_events = [data for name, data in events if name == "complete"]

    assert len(complete_events) == 1
    assert any(e.get("complexity") == "moderate" for e in progress_events)
    assert any(e.get("subquestions") for e in progress_events)
    assert any(e.get("tool_calls") for e in progress_events)
    assert any(e.get("evaluation") for e in progress_events)

    session_id = complete_events[0]["session_id"]

    # 2. Generate new report directly from existing evidence (report_only=True) — zero new tool calls!
    cont_resp = client.post(
        f"/api/v1/agent/sessions/{session_id}/continue",
        json={
            "query": "Generate a concise report from the previously discovered evidence.",
            "reuse_previous_evidence": True,
            "report_only": True,
        },
    )
    assert cont_resp.status_code == 200
    turn2 = cont_resp.json()["turns"][1]
    assert turn2["mode"] == "synthesize_existing"
    assert turn2["metrics"]["tool_calls_count"] == 0
    assert "research_retrieval" not in turn2["metrics"]["nodes_executed"]
    assert len(turn2["evidence"]) >= 1
    assert any("Key Findings:" in p or "Open Gaps:" in p for p in captured_prompts)

    # 3. SSE stream error persists failed status cleanly
    mode["behavior"] = "outage"
    err_sse = client.post(
        f"/api/v1/agent/sessions/{session_id}/continue/stream",
        json={"query": "Trigger rate limit during SSE"},
    )
    assert err_sse.status_code == 200
    err_events = _parse_sse(err_sse.text)
    assert any(name == "error" and data.get("status_code") == 429 for name, data in err_events)

    status_resp = client.get(f"/api/v1/agent/sessions/{session_id}/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["status"] == "failed"

    engine.dispose()
    dispose_engines()
