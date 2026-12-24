"""Phase 11 Step 5 tests for balanced, cognitively diverse, strictly verified Study Mode."""

import json
from pathlib import Path
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.models.entities import Base, Document, DocumentChunk, StudyMaterial
from app.schemas.intelligence import StudyGenerateRequest
from app.services import llm_service, study_service
from app.utils.auth import AuthenticatedUser


def test_study_mode_balanced_late_sections_diversity_dedup_and_strict_citations(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "phase11_study.db"
    engine = create_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(engine)
    user = AuthenticatedUser(id=uuid4(), email="learner@example.com", role="authenticated")

    SessionLocal = sessionmaker(bind=engine)
    with SessionLocal() as db:
        doc = Document(
            user_id=user.id,
            title="Neural Retrieval Evaluation",
            original_filename="neural_eval.pdf",
            file_type="pdf",
            processing_status="completed",
            total_pages=10,
        )
        db.add(doc)
        db.flush()

        filler = "Background overview of standard text indexing pipelines and query token preprocessing workflows. " * 6
        chunks = [
            (0, 1, f"# Abstract\nOverview of dense neural retrieval methodology and baseline comparisons. {filler}"[:620]),
            (1, 2, f"History A\n{filler}"[:620]),
            (2, 3, f"History B\n{filler}"[:620]),
            (3, 4, f"History C\n{filler}"[:620]),
            (4, 5, f"History D\n{filler}"[:620]),
            (5, 6, f"History E\n{filler}"[:620]),
            (6, 7, ("## 4. Quantitative Results\n| System | Recall@10 | Latency |\n| Hybrid-RRF | 94.2% | 22ms |\n" + filler)[:620]),
            (7, 8, f"Qualitative user study commentary. {filler}"[:620]),
            (8, 9, ("## 5. Limitations\nMemory reaches 4.8 GB at 1M vectors; degrades past 500 QPS without quantization. " + filler)[:620]),
            (9, 10, ("## 6. Conclusion\nUse Hybrid-RRF for recall-critical QA under sub-50ms SLA. " + filler)[:620]),
        ]
        for idx, page, content in chunks:
            db.add(
                DocumentChunk(
                    document_id=doc.id,
                    user_id=user.id,
                    chunk_index=idx,
                    page_number=page,
                    content=content,
                    embedding=[0.1] * 384,
                )
            )
        db.commit()

        captured = {}

        def fake_study_llm(messages, settings, http_client=None, temperature=None, max_tokens=None):
            captured["prompt"] = messages[-1]["content"]
            captured["system"] = messages[0]["content"]
            captured["max_tokens"] = max_tokens
            if "multiple-choice questions" in captured["prompt"]:
                return (
                    json.dumps(
                        {
                            "questions": [
                                {
                                    "question": "What Recall@10 score does Hybrid-RRF achieve?",
                                    "options": ["78.4%", "85.0%", "94.2%", "99.1%"],
                                    "correct_index": 2,
                                    "explanation": "Results table reports 94.2% Recall@10.",
                                    "cognitive_level": "recall",
                                    "topic": "Quantitative Results",
                                    "source_number": 2,
                                },
                                {
                                    # Near-duplicate of Q1 — MUST be deduplicated!
                                    "question": "What Recall@10 score did Hybrid-RRF achieve in results?",
                                    "options": ["78.4%", "85.0%", "94.2%", "99.1%"],
                                    "correct_index": 2,
                                    "explanation": "Duplicate question.",
                                    "cognitive_level": "recall",
                                    "topic": "Quantitative Results",
                                    "source_number": 2,
                                },
                                {
                                    # Duplicate option text — MUST be dropped!
                                    "question": "Which option is malformed?",
                                    "options": ["Same", "same", "Other", "Another"],
                                    "correct_index": 0,
                                    "explanation": "Bad options.",
                                    "cognitive_level": "conceptual",
                                    "topic": "Validation",
                                    "source_number": 1,
                                },
                                {
                                    # Invalid source_number 99 — MUST NOT silently fall back to Source 1!
                                    "question": "Given a 600 QPS production workload without quantization, what bottleneck arises?",
                                    "options": [
                                        "Latency degrades past 500 QPS",
                                        "Disk IOPS double",
                                        "Cosine score inverts",
                                        "BM25 index corrupts",
                                    ],
                                    "correct_index": 0,
                                    "explanation": "Source reports degradation past 500 QPS.",
                                    "cognitive_level": "scenario",
                                    "topic": "Limitations",
                                    "source_number": 99,
                                },
                                {
                                    "question": "Why choose Hybrid-RRF over lexical-only search under a sub-50ms SLA?",
                                    "options": [
                                        "It eliminates vector memory",
                                        "It achieves 94.2% Recall@10 while staying at 22ms latency",
                                        "It removes all latency overhead",
                                        "It avoids ranking altogether",
                                    ],
                                    "correct_index": 1,
                                    "explanation": "Balances high recall with 22ms latency.",
                                    "cognitive_level": "analytical",
                                    "topic": "Trade-offs",
                                    "source_number": 3,
                                },
                            ]
                        }
                    ),
                    "mock-model",
                )
            if "flashcards" in captured["prompt"]:
                return (
                    json.dumps(
                        {
                            "flashcards": [
                                {
                                    "front": "What memory limit is reported at 1M vectors?",
                                    "back": "4.8 GB RAM.",
                                    "topic": "Limitations",
                                    "cognitive_level": "recall",
                                    "source_number": 3,
                                },
                                {
                                    "front": "What memory limit is reported at 1M vectors in the document?",
                                    "back": "4.8 GB RAM.",
                                    "topic": "Limitations",
                                    "cognitive_level": "recall",
                                    "source_number": 3,
                                },
                            ]
                        }
                    ),
                    "mock-model",
                )
            return (
                json.dumps(
                    {
                        "questions": [
                            {
                                "question_type": "long_answer",
                                "question": "Evaluate Hybrid-RRF suitability for a 1M-vector real-time QA system.",
                                "suggested_answer": "Meets sub-50ms SLA at 22ms but needs quantization above 500 QPS and 4.8 GB RAM.",
                                "cognitive_level": "application",
                                "topic": "System Design",
                                "source_number": 3,
                            }
                        ]
                    }
                ),
                "mock-model",
            )

        monkeypatch.setattr(llm_service, "generate_chat_completion", fake_study_llm)
        tight_settings = Settings(
            _env_file=None,
            DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
            OPENROUTER_API_KEY="k",
            PHASE5_BATCH_MAX_CHARS=3000,
        )

        # 1. Hard MCQ generation tests balanced late selection, doc type, cognitive levels, dedup, bad options & strict citations
        res = study_service.generate_study_material(
            db,
            user,
            StudyGenerateRequest(document_ids=[doc.id], material_type="mcq", difficulty="hard", count=5),
            tight_settings,
        )
        assert "RESEARCH PAPER" in captured["prompt"]
        assert "Difficulty: HARD" in captured["prompt"]
        assert "94.2%" in captured["prompt"]  # Late-section p.7 results included!
        assert "4.8 GB" in captured["prompt"]  # Late-section p.9 limitations included!
        assert captured["max_tokens"] == 2400

        assert res.coverage is not None and res.coverage.is_partial is True
        assert res.coverage.total_chunks == 10
        assert len(res.coverage.omitted_pages) > 0
        assert res.duplicates_removed_count == 1
        assert res.rejected_citations_count == 1
        assert len(res.mcqs) == 3  # 5 raw - 1 dup - 1 dup-options
        assert {q.cognitive_level for q in res.mcqs} == {"recall", "scenario", "analytical"}
        unverified_q = next(q for q in res.mcqs if q.cognitive_level == "scenario")
        assert unverified_q.is_source_verified is False
        assert unverified_q.source_document is None  # Did NOT silently fall back to Source 1!
        assert unverified_q.page_number is None
        assert unverified_q.excerpt is None
        assert any("invalid source citations" in w.lower() for w in res.validation_warnings)
        assert any("malformed mcq" in w.lower() for w in res.validation_warnings)

        # 2. Flashcard dedup & excerpt preservation
        fc = study_service.generate_study_material(
            db,
            user,
            StudyGenerateRequest(document_ids=[doc.id], material_type="flashcard", difficulty="easy", count=3),
            tight_settings,
        )
        assert "Difficulty: EASY" in captured["prompt"]
        assert fc.duplicates_removed_count == 1
        assert len(fc.flashcards) == 1
        assert fc.flashcards[0].excerpt is not None

        # 3. Legacy study record deserializes cleanly
        db.add(
            StudyMaterial(
                user_id=user.id,
                document_id=doc.id,
                material_type="mcq",
                difficulty="medium",
                payload={
                    "display_type": "mcq",
                    "document_ids": [str(doc.id)],
                    "document_titles": [doc.title],
                    "mcqs": [
                        {
                            "id": "q_1",
                            "question": "Legacy question?",
                            "options": ["A", "B", "C", "D"],
                            "correct_index": 0,
                            "correct_answer": "A",
                            "explanation": "Legacy explanation.",
                        }
                    ],
                    "flashcards": [],
                    "important_questions": [],
                    "last_score": None,
                    "model_used": "legacy-model",
                },
            )
        )
        db.commit()
        listed = study_service.list_user_study_materials(db, user)
        assert len(listed) == 3

    engine.dispose()
