"""Phase 11 stabilization tests: Research Intelligence structured-output reliability & Agent partial-state preservation."""

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.models.entities import Base, Document, DocumentChunk, StudyMaterial
from app.schemas.agent import AgentResearchRequest
from app.schemas.intelligence import (
    ConceptRelationshipItem,
    ResearchContradictionLLMItem,
    ResearchFindingLLMItem,
    ResearchLLMOutput,
    ResearchNamedEntities,
)
from app.services import agent_service, llm_service, research_service
from app.services.document_context_service import SourceReference
from app.services.llm_service import LLMServiceError
from app.utils.auth import AuthenticatedUser


def test_research_schemas_coerce_edge_case_types_without_defaulting_source_to_1() -> None:
    # Null, bool, invalid string -> None (NEVER defaulted to 1)
    assert ResearchFindingLLMItem(finding="Unverified claim", source_number=None).source_number is None
    assert ResearchFindingLLMItem(finding="Bool source", source_number=True).source_number is None
    assert ResearchFindingLLMItem(finding="Junk source", source_number="unknown").source_number is None
    # Numeric string and [Source N] token -> exact int
    assert ResearchFindingLLMItem(finding="Numeric string", source_number="3").source_number == 3
    assert ResearchFindingLLMItem(finding="Token source", source_number="[Source 4]").source_number == 4

    rel = ConceptRelationshipItem(
        source_concept="RAG",
        relationship="improves",
        target_concept="Grounding",
        evidence="Section 3",
        source_numbers=["2", "[Source 5]", None, True, "bad"],
    )
    assert rel.source_numbers == [2, 5]

    contra = ResearchContradictionLLMItem(
        point="Latency",
        details="Conflicts",
        source_numbers="[Source 7]",
    )
    assert contra.source_numbers == [7]

    entities = ResearchNamedEntities(
        authors=None,
        models_or_algorithms="Not mentioned",
        datasets=["MS MARCO", None, 42, "  "],
        organizations_or_tools="n/a",
    )
    assert entities.authors == []
    assert entities.models_or_algorithms == []
    assert entities.datasets == ["MS MARCO", "42"]
    assert entities.organizations_or_tools == []


def test_batch_digest_coerces_nested_entities_and_filters_malformed_entries() -> None:
    digest = research_service._ResearchBatchDigest.model_validate(
        {
            "findings": [
                {"finding": "Valid finding with 92.1% F1", "source_number": "2"},
                "stray string instead of dict",
                None,
                {"finding": "Second valid finding", "source_number": None},
            ],
            "inferences": "not a list",
            "entities": {
                "authors": None,
                "models_or_algorithms": "GPT-OSS-120B",
                "datasets": ["BEIR", None, ""],
                "organizations_or_tools": 123,
            },
            "contradictions": [{"point": "P", "details": "D", "source_numbers": [1, 2]}, 99],
            "relationships": [{"source_concept": "A", "relationship": "uses", "target_concept": "B", "source_numbers": [1]}, "bad"],
            "cited_sources": [1, "2", True, "bad", None],
        }
    )
    assert len(digest.findings) == 2
    assert digest.inferences == []
    assert digest.entities == {
        "authors": [],
        "models_or_algorithms": ["GPT-OSS-120B"],
        "datasets": ["BEIR"],
        "organizations_or_tools": [],
    }
    assert len(digest.contradictions) == 1
    assert len(digest.relationships) == 1
    assert digest.cited_sources == [1, 2]


def test_validate_finding_items_flags_none_source_without_fallback() -> None:
    source_map = {
        1: SourceReference(
            source_number=1,
            document_id=uuid4(),
            filename="a.pdf",
            document_title="Doc A",
            chunk_id=uuid4(),
            chunk_index=0,
            page_number=1,
            excerpt="Excerpt 1",
        )
    }
    findings, valid_refs, rejected = research_service._validate_finding_items(
        [
            ResearchFindingLLMItem(finding="Grounded fact", source_number=1),
            ResearchFindingLLMItem(finding="Missing source", source_number=None),
            ResearchFindingLLMItem(finding="Out of range", source_number=99),
        ],
        source_map=source_map,
        default_evidence_type="direct_finding",
    )
    assert valid_refs == [1]
    assert rejected == 2
    assert findings[0].is_source_verified is True and findings[0].source_number == 1
    assert findings[1].is_source_verified is False and findings[1].source_number is None and findings[1].page_number is None
    assert findings[2].is_source_verified is False and findings[2].source_number is None and findings[2].page_number is None


def test_large_map_outputs_preserved_and_deduplicated_in_hierarchical_reduce(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "phase11_stab_ri.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    user = AuthenticatedUser(id=uuid4(), email="ri@example.com", role="authenticated")
    SessionLocal = sessionmaker(bind=engine)

    with SessionLocal() as db:
        doc = Document(
            user_id=user.id,
            title="AI Engineering Guide",
            original_filename="ai_guide.pdf",
            file_type="pdf",
            processing_status="completed",
            total_pages=10,
        )
        db.add(doc)
        db.flush()
        filler = "Detailed evaluation protocol, latency trade-offs, and retrieval tuning notes. " * 12
        for i in range(6):
            db.add(
                DocumentChunk(
                    document_id=doc.id,
                    user_id=user.id,
                    chunk_index=i,
                    page_number=i + 1,
                    content=f"## Section {i + 1}\nMetric M{i + 1}={80 + i}% recall. {filler}",
                    embedding=[0.1] * 384,
                )
            )
        db.commit()

        captured_calls = []

        def fake_llm(messages, settings, http_client=None, temperature=None, max_tokens=None):
            prompt = messages[-1]["content"]
            captured_calls.append({"prompt": prompt, "max_tokens": max_tokens})
            if "Extract ALL important grounded evidence" in prompt:
                # Return 8 findings (> old 5-item cap) with a duplicate line, plus coerced entities/sources
                return (
                    json.dumps(
                        {
                            "findings": [
                                {"finding": f"Distinct metric finding {k}: {80 + k}% Recall@10", "source_number": "1"}
                                for k in range(1, 9)
                            ]
                            + [{"finding": "Distinct metric finding 1: 81% Recall@10", "source_number": "1"}],
                            "inferences": [{"finding": "Hybrid fusion balances latency and recall.", "source_number": "[Source 1]"}],
                            "concepts": ["RAG", "RAG", "Reranking"],
                            "entities": {"authors": None, "models_or_algorithms": "MiniLM", "datasets": ["BEIR"], "organizations_or_tools": []},
                            "arguments": ["Arg A", "arg a"],
                            "methodologies": ["Cross-encoder reranking"],
                            "results_and_conclusions": ["Late-section metric 85% Recall@10"],
                            "contradictions": [],
                            "relationships": [{"source_concept": "RAG", "relationship": "uses", "target_concept": "Reranking", "evidence": "Section 1", "source_numbers": ["1"]}],
                            "explicit_gaps": ["Missing quantized latency table"],
                            "unanswered_questions": [],
                            "cited_sources": ["1"],
                        }
                    ),
                    "mock-groq",
                )
            # Final synthesis call
            return (
                json.dumps(
                    {
                        "document_type": "technical_doc",
                        "executive_overview": "Comprehensive synthesis preserving all 8 findings [Source 1].",
                        "key_findings": [
                            {"finding": f"Distinct metric finding {k}: {80 + k}% Recall@10", "evidence_type": "direct_finding", "source_number": "1"}
                            for k in range(1, 9)
                        ],
                        "inferences": [{"finding": "Hybrid fusion balances latency and recall.", "evidence_type": "inference", "source_number": None}],
                        "important_concepts": ["RAG", "Reranking"],
                        "named_entities": {"authors": None, "models_or_algorithms": "MiniLM", "datasets": ["BEIR"], "organizations_or_tools": []},
                        "main_arguments": ["Arg A"],
                        "methodologies": ["Cross-encoder reranking"],
                        "results_and_conclusions": ["Late-section metric 85% Recall@10"],
                        "contradictions": [],
                        "supported_research_gaps": ["Missing quantized latency table"],
                        "unanswered_questions": [],
                        "research_opportunities": ["Benchmark int8 cross-encoder reranking."],
                        "concept_relationships": [{"source_concept": "RAG", "relationship": "uses", "target_concept": "Reranking", "evidence": "Section 1", "source_numbers": ["1"]}],
                        "common_themes": ["Retrieval Quality"],
                        "cited_sources": [1],
                    }
                ),
                "mock-groq",
            )

        monkeypatch.setattr(llm_service, "generate_chat_completion", fake_llm)
        settings = Settings(
            _env_file=None,
            DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
            OPENROUTER_API_KEY="k",
            PHASE5_BATCH_MAX_CHARS=1200,
            PHASE5_MAX_BATCHES_PER_DOC=6,
        )
        report = research_service.analyze_documents(db, user, [doc.id], settings=settings)

        assert len(captured_calls) >= 2
        assert captured_calls[0]["max_tokens"] == 2200  # updated research_map preset
        assert captured_calls[-1]["max_tokens"] == 3000  # updated research_synthesize preset
        # Deduplication removes duplicate finding/concept/argument before synthesis
        reduce_prompt = captured_calls[-1]["prompt"]
        assert reduce_prompt.count("Distinct metric finding 1: 81% Recall@10") == reduce_prompt.count("Distinct metric finding 2: 82% Recall@10")
        # All 8 findings retained (no 5-item cap!)
        assert len(report.key_findings) == 8
        # Inference with null source_number is flagged unverified (not defaulted to Source 1)
        assert report.inferences[0].is_source_verified is False
        assert report.inferences[0].source_number is None
        assert report.rejected_citations_count >= 1
    engine.dispose()


def test_truncated_json_repair_caps_preview_and_logs_sanitized_diagnostics(monkeypatch, caplog) -> None:
    secret_marker = "CONFIDENTIAL_DOCUMENT_SECRET_XYZ"
    truncated_blob = '{"executive_overview": "' + (secret_marker + " ") * 180  # > 5,000 chars, unclosed
    calls = []

    def fake_chat(messages, settings, http_client=None, temperature=None, max_tokens=None):
        calls.append({"messages": messages, "max_tokens": max_tokens})
        return truncated_blob, "mock-model"

    monkeypatch.setattr(llm_service, "generate_chat_completion", fake_chat)
    settings = Settings(_env_file=None, DATABASE_URL="sqlite:///:memory:", OPENROUTER_API_KEY="sk-secret-key-999")

    with caplog.at_level(logging.WARNING, logger="app.services.llm_service"):
        with pytest.raises(LLMServiceError) as exc_info:
            llm_service.generate_structured_json(
                messages=[{"role": "user", "content": f"Analyze {secret_marker}"}],
                schema_cls=ResearchLLMOutput,
                settings=settings,
                max_tokens=2200,
            )

    assert exc_info.value.error_code == "malformed_structured_output"
    assert "cut off" in str(exc_info.value).lower()
    assert len(calls) == 2
    # Repair call MUST cap preview (not replay raw_text[:4500]) and scale retry_max_tokens >= 2800
    preview = calls[1]["messages"][-2]["content"]
    assert len(preview) <= 620
    assert preview.endswith("... [truncated]")
    assert calls[1]["max_tokens"] >= 2800
    # Log MUST be sanitized — no document secrets or API keys
    joined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "llm_event=structured_validation_failed" in joined_logs
    assert "reason=truncated_unclosed_json" in joined_logs
    assert secret_marker not in joined_logs
    assert "sk-secret-key-999" not in joined_logs


def test_schema_validation_failure_logs_field_locations_without_doc_content(monkeypatch, caplog) -> None:
    secret_marker = "PRIVATE_PATIENT_TEXT_ABC"
    bad_payload = json.dumps({"wrong_field": secret_marker})

    monkeypatch.setattr(
        llm_service,
        "generate_chat_completion",
        lambda messages, settings, http_client=None, temperature=None, max_tokens=None: (bad_payload, "mock-model"),
    )
    settings = Settings(_env_file=None, DATABASE_URL="sqlite:///:memory:", OPENROUTER_API_KEY="sk-secret-key-999")

    with caplog.at_level(logging.WARNING, logger="app.services.llm_service"):
        with pytest.raises(LLMServiceError) as exc_info:
            llm_service.generate_structured_json(
                messages=[{"role": "user", "content": secret_marker}],
                schema_cls=ResearchLLMOutput,
                settings=settings,
                max_tokens=1800,
            )

    assert exc_info.value.error_code == "malformed_structured_output"
    joined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "llm_event=structured_validation_failed" in joined_logs
    assert "fields:executive_overview:missing" in joined_logs
    assert secret_marker not in joined_logs


def test_agent_preserves_partial_evidence_on_429_and_cancel(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "phase11_stab_agent.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    user = AuthenticatedUser(id=uuid4(), email="ag@example.com", role="authenticated")
    SessionLocal = sessionmaker(bind=engine)

    with SessionLocal() as db:
        doc = Document(
            user_id=user.id,
            title="Agent Test Doc",
            original_filename="agent_test.pdf",
            file_type="pdf",
            processing_status="completed",
            total_pages=2,
        )
        db.add(doc)
        db.flush()
        chunk = DocumentChunk(
            document_id=doc.id,
            user_id=user.id,
            chunk_index=0,
            page_number=1,
            content="Partial evidence discovered before quota failure.",
            embedding=[0.1] * 384,
        )
        db.add(chunk)
        db.commit()

        partial_state = {
            "research_objective": "Inspect quota preservation",
            "complexity": "moderate",
            "subquestions": ["What evidence exists?"],
            "research_plan": [
                {
                    "step_number": 1,
                    "title": "Search docs",
                    "description": "Retrieve grounded chunks",
                    "tool_hint": "hybrid_search",
                    "status": "completed",
                }
            ],
            "evidence_collection": [
                {
                    "evidence_id": "ev-1",
                    "source_number": 1,
                    "document_id": str(doc.id),
                    "filename": "agent_test.pdf",
                    "document_title": "Agent Test Doc",
                    "chunk_id": str(chunk.id),
                    "chunk_index": 0,
                    "page_number": 1,
                    "excerpt": "Partial evidence discovered before quota failure.",
                    "content": "Partial evidence discovered before quota failure.",
                }
            ],
            "tool_calls": [
                {
                    "tool_name": "hybrid_search",
                    "arguments": {"query": "quota"},
                    "result_count": 1,
                    "status": "success",
                    "summary": "Found 1 chunk",
                }
            ],
            "nodes_executed": ["research_planning", "evidence_retrieval"],
        }

        class _FakeGraph429:
            def invoke(self, state, config=None):
                raise LLMServiceError(
                    "Rate limit reached across all configured providers. Please retry shortly.",
                    status_code=429,
                    error_code="rate_limit",
                )

            def stream(self, state, config=None, stream_mode="updates"):
                yield {"research_planning": {"research_plan": partial_state["research_plan"]}}
                yield {"evidence_retrieval": {"evidence_collection": partial_state["evidence_collection"]}}
                raise LLMServiceError(
                    "Rate limit reached across all configured providers. Please retry shortly.",
                    status_code=429,
                    error_code="rate_limit",
                )

            def get_state(self, config):
                return SimpleNamespace(values=partial_state)

        monkeypatch.setattr(
            agent_service,
            "_prepare_graph_execution",
            lambda **kwargs: (
                SimpleNamespace(tool_calls_used=1),
                _FakeGraph429(),
                {},
                {"configurable": {"thread_id": "t-1"}},
            ),
        )
        settings = Settings(_env_file=None, DATABASE_URL=f"sqlite:///{db_path.as_posix()}", OPENROUTER_API_KEY="k")

        # 1) Sync _execute_turn raises 429 AND persists partial evidence/plan/tools/nodes
        with pytest.raises(LLMServiceError) as exc_info:
            agent_service._execute_turn(
                db=db,
                user=user,
                query="Inspect quota preservation",
                scope_type="document",
                scope_id=doc.id,
                document_ids=[doc.id],
                settings=settings,
            )
        assert exc_info.value.status_code == 429

        rows = db.query(StudyMaterial).filter(StudyMaterial.material_type == "agent_session").all()
        assert len(rows) == 1
        saved_turn = rows[0].payload["turns"][0]
        assert saved_turn["metrics"]["status"] == "failed"
        assert len(saved_turn["evidence"]) == 1
        assert len(saved_turn["plan"]) == 1
        assert len(saved_turn["tool_calls"]) == 1
        assert saved_turn["metrics"]["nodes_executed"] == ["research_planning", "evidence_retrieval"]

        # 2) Streaming SSE emits error event AND persists partial evidence on 429
        events = list(
            agent_service.stream_research_session(
                db=db,
                user=user,
                payload=AgentResearchRequest(query="Inspect SSE quota", scope_type="document", scope_id=doc.id, document_ids=[doc.id]),
                settings=settings,
            )
        )
        assert any("event: error" in e and '"status_code": 429' in e for e in events)
        rows = db.query(StudyMaterial).filter(StudyMaterial.material_type == "agent_session").all()
        assert len(rows) == 2
        sse_turn = max(rows, key=lambda r: len(r.payload.get("turns", []))).payload["turns"][0] if len(rows) == 1 else rows[-1].payload["turns"][0]
        assert len(sse_turn["evidence"]) == 1
        assert len(sse_turn["tool_calls"]) == 1
        assert "research_planning" in sse_turn["metrics"]["nodes_executed"]

    engine.dispose()


def test_agent_stream_preserves_partial_state_on_cancel(tmp_path: Path, monkeypatch) -> None:
    import threading

    db_path = tmp_path / "phase11_stab_cancel.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    user = AuthenticatedUser(id=uuid4(), email="c@example.com", role="authenticated")
    SessionLocal = sessionmaker(bind=engine)

    with SessionLocal() as db:
        doc = Document(
            user_id=user.id,
            title="Cancel Doc",
            original_filename="cancel.pdf",
            file_type="pdf",
            processing_status="completed",
            total_pages=1,
        )
        db.add(doc)
        db.flush()
        chunk = DocumentChunk(
            document_id=doc.id,
            user_id=user.id,
            chunk_index=0,
            page_number=1,
            content="Saved before cancel.",
            embedding=[0.1] * 384,
        )
        db.add(chunk)
        db.commit()

        partial_state = {
            "research_objective": "Cancel test",
            "complexity": "simple",
            "subquestions": [],
            "research_plan": [{"step_number": 1, "title": "Plan", "description": "Desc", "status": "completed"}],
            "evidence_collection": [
                {
                    "evidence_id": "ev-c1",
                    "source_number": 1,
                    "document_id": str(doc.id),
                    "filename": "cancel.pdf",
                    "document_title": "Cancel Doc",
                    "chunk_id": str(chunk.id),
                    "chunk_index": 0,
                    "page_number": 1,
                    "excerpt": "Saved before cancel.",
                }
            ],
            "tool_calls": [{"tool_name": "hybrid_search", "result_count": 1, "status": "success"}],
            "nodes_executed": ["research_planning"],
        }
        cancel_event = threading.Event()

        class _FakeGraphCancel:
            def stream(self, state, config=None, stream_mode="updates"):
                yield {"research_planning": {"research_plan": partial_state["research_plan"]}}
                cancel_event.set()
                yield {"evidence_retrieval": {"evidence_collection": partial_state["evidence_collection"]}}

            def get_state(self, config):
                return SimpleNamespace(values=partial_state)

        monkeypatch.setattr(
            agent_service,
            "_prepare_graph_execution",
            lambda **kwargs: (
                SimpleNamespace(tool_calls_used=1),
                _FakeGraphCancel(),
                {},
                {"configurable": {"thread_id": "t-cancel"}},
            ),
        )
        settings = Settings(_env_file=None, DATABASE_URL=f"sqlite:///{db_path.as_posix()}", OPENROUTER_API_KEY="k")

        events = list(
            agent_service.stream_research_session(
                db=db,
                user=user,
                payload=AgentResearchRequest(query="Cancel test", scope_type="document", scope_id=doc.id, document_ids=[doc.id]),
                settings=settings,
                cancel_event=cancel_event,
            )
        )
        assert any('"cancelled": true' in e for e in events)
        saved = db.query(StudyMaterial).filter(StudyMaterial.material_type == "agent_session").one()
        turn = saved.payload["turns"][0]
        assert turn["metrics"]["status"] == "failed"
        assert len(turn["evidence"]) == 1
        assert len(turn["plan"]) == 1
        assert len(turn["tool_calls"]) == 1

    engine.dispose()


def test_all_providers_exhausted_does_not_claim_success_and_respects_cooldown() -> None:
    llm_service.reset_provider_cooldowns()
    call_count = {"groq": 0, "openrouter": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if "groq.com" in str(request.url):
            call_count["groq"] += 1
            return httpx.Response(429, headers={"Retry-After": "30"}, json={"error": {"message": "Rate limit exceeded"}})
        call_count["openrouter"] += 1
        return httpx.Response(429, headers={"Retry-After": "60"}, json={"error": {"message": "free-models-per-day exceeded"}})

    transport = httpx.MockTransport(handler)
    settings = Settings(
        _env_file=None,
        DATABASE_URL="sqlite:///:memory:",
        LLM_PROVIDER="groq",
        LLM_FALLBACK_PROVIDER="openrouter",
        GROQ_API_KEY="gsk-test",
        GROQ_MODEL="qwen/qwen3.8-27b",
        GROQ_FALLBACK_MODEL="openai/gpt-oss-120b",
        OPENROUTER_API_KEY="sk-or-test",
        OPENROUTER_MODEL="nvidia/nemotron-3.5-lightning:free",
        LLM_MAX_RETRIES=2,
    )
    with httpx.Client(transport=transport) as client:
        with pytest.raises(LLMServiceError) as exc_info:
            llm_service.generate_chat_completion(
                messages=[{"role": "user", "content": "Hello"}],
                settings=settings,
                http_client=client,
            )

    assert exc_info.value.status_code == 429
    # Fast-fail on long Retry-After (>4s) — each candidate tried once, zero runaway retry loops!
    assert call_count["groq"] == 2  # primary Groq model + fallback Groq model
    assert call_count["openrouter"] == 1
    llm_service.reset_provider_cooldowns()
