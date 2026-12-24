"""Controlled, user-scoped tool registry and execution wrappers for the LangGraph Research Agent."""

from dataclasses import dataclass, field
import threading
import time
from typing import Any
from uuid import UUID

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.database.session import apply_rls_context
from app.models.entities import Document
from app.schemas.agent import AgentToolCallRecord
class AgentToolPermissionError(Exception):
    """Raised when an unapproved tool, invalid scope, or tool budget violation occurs."""


class AgentCancelledError(Exception):
    """Raised when an in-flight research agent execution is cancelled by client disconnect."""


from app.services import (
    comparison_service,
    document_context_service,
    document_service,
    retrieval_service,
    summarization_service,
)
from app.services.retrieval_service import COMPLETED_STATUSES, RetrievedChunk, make_excerpt
from app.utils.auth import AuthenticatedUser

APPROVED_AGENT_TOOLS = frozenset(
    {
        "semantic_search",
        "keyword_search",
        "hybrid_search",
        "get_document_details",
        "summarize_document",
        "compare_documents",
        "retrieve_document_context",
    }
)


class _SearchToolInput(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    limit: int = Field(default=6, ge=1, le=12)
    document_id: UUID | None = None


class _DocumentDetailsInput(BaseModel):
    document_id: UUID | None = None


class _SummarizeDocumentInput(BaseModel):
    document_id: UUID
    summary_type: str = Field(default="short")


class _CompareDocumentsInput(BaseModel):
    document_ids: list[UUID] = Field(..., min_length=2, max_length=5)
    focus: str | None = Field(default=None, max_length=400)


class _RetrieveContextInput(BaseModel):
    document_id: UUID
    max_chunks: int = Field(default=4, ge=1, le=10)


@dataclass
class AgentToolContext:
    """Execution context enforcing user ownership, scope boundaries, and tool-call limits."""

    db: Session
    user: AuthenticatedUser
    settings: Settings
    scope_type: str = "all"
    scope_id: UUID | None = None
    allowed_document_ids: list[UUID] = field(default_factory=list)
    http_client: httpx.Client | None = None
    max_tool_calls: int = 12
    tool_calls_used: int = 0
    cancel_event: threading.Event | None = None

    def is_cancelled(self) -> bool:
        return bool(self.cancel_event is not None and self.cancel_event.is_set())

    def raise_if_cancelled(self) -> None:
        if self.is_cancelled():
            raise AgentCancelledError("Research execution cancelled by client disconnect.")


def list_scoped_processed_documents(ctx: AgentToolContext) -> list[dict[str, Any]]:
    """Return metadata summaries of processed documents accessible inside this agent's scope."""
    apply_rls_context(ctx.db, ctx.user.id, ctx.user.email)
    stmt = (
        select(Document)
        .where(
            Document.user_id == ctx.user.id,
            Document.processing_status.in_(COMPLETED_STATUSES),
        )
        .order_by(Document.created_at.desc())
    )
    if ctx.allowed_document_ids:
        stmt = stmt.where(Document.id.in_(ctx.allowed_document_ids))
    elif ctx.scope_type == "document" and ctx.scope_id is not None:
        stmt = stmt.where(Document.id == ctx.scope_id)
    elif ctx.scope_type == "collection" and ctx.scope_id is not None:
        stmt = stmt.where(Document.collection_id == ctx.scope_id)

    rows = ctx.db.execute(stmt).scalars().all()
    return [
        {
            "document_id": str(doc.id),
            "title": doc.title,
            "filename": doc.original_filename,
            "file_type": doc.file_type,
            "category": doc.category,
            "page_count": doc.total_pages,
        }
        for doc in rows
    ]


def _effective_search_scope(
    ctx: AgentToolContext,
    requested_document_id: UUID | None = None,
) -> tuple[str, UUID | None]:
    if requested_document_id is not None:
        if ctx.allowed_document_ids and requested_document_id not in ctx.allowed_document_ids:
            raise AgentToolPermissionError("Requested document is outside the selected research scope.")
        # Verify user ownership via document_service
        document_service.get_owned_document_record(ctx.db, ctx.user, requested_document_id)
        return "document", requested_document_id
    if ctx.scope_type == "document" and ctx.scope_id is not None:
        return "document", ctx.scope_id
    if ctx.scope_type == "collection" and ctx.scope_id is not None:
        return "collection", ctx.scope_id
    return "all", None


def _chunk_to_evidence_dict(
    chunk: RetrievedChunk,
    tool_used: str,
    step_number: int | None = None,
    score_override: float | None = None,
) -> dict[str, Any]:
    score = score_override
    if score is None:
        score = chunk.hybrid_score or chunk.semantic_score or chunk.keyword_score
    return {
        "evidence_id": str(chunk.chunk_id),
        "document_id": str(chunk.document_id),
        "filename": chunk.filename,
        "document_title": chunk.document_title,
        "chunk_id": str(chunk.chunk_id),
        "chunk_index": chunk.chunk_index,
        "page_number": chunk.page_number,
        "excerpt": make_excerpt(chunk.content, max_chars=280),
        "content": chunk.content,
        "step_number": step_number,
        "tool_used": tool_used,
        "relevance_note": "",
        "score": round(float(score), 4) if score is not None else None,
    }


def _filter_allowed_chunks(ctx: AgentToolContext, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    if not ctx.allowed_document_ids:
        return chunks
    allowed_set = set(ctx.allowed_document_ids)
    return [c for c in chunks if c.document_id in allowed_set]


def execute_agent_tool(
    ctx: AgentToolContext,
    tool_name: str,
    raw_args: dict[str, Any] | None = None,
    step_number: int | None = None,
    iteration: int = 1,
) -> tuple[list[dict[str, Any]], str, AgentToolCallRecord]:
    """Execute one strictly approved, user-scoped tool and return evidence + audit record."""
    started = time.perf_counter()
    safe_args = dict(raw_args or {})

    if tool_name not in APPROVED_AGENT_TOOLS:
        record = AgentToolCallRecord(
            tool_name=tool_name,
            arguments=safe_args,
            result_count=0,
            status="blocked",
            summary=f"Rejected unapproved tool '{tool_name}'.",
            duration_ms=int((time.perf_counter() - started) * 1000),
            step_number=step_number,
            iteration=iteration,
        )
        raise AgentToolPermissionError(record.summary)

    if ctx.tool_calls_used >= ctx.max_tool_calls:
        record = AgentToolCallRecord(
            tool_name=tool_name,
            arguments=safe_args,
            result_count=0,
            status="blocked",
            summary=f"Tool call budget exceeded ({ctx.max_tool_calls} max).",
            duration_ms=int((time.perf_counter() - started) * 1000),
            step_number=step_number,
            iteration=iteration,
        )
        return [], record.summary, record

    ctx.tool_calls_used += 1

    try:
        if tool_name == "semantic_search":
            parsed = _SearchToolInput.model_validate(safe_args)
            eff_scope, eff_id = _effective_search_scope(ctx, parsed.document_id)
            chunks = retrieval_service.semantic_search(
                db=ctx.db,
                user=ctx.user,
                query=parsed.query,
                settings=ctx.settings,
                limit=parsed.limit,
                scope_type=eff_scope,
                scope_id=eff_id,
            )
            chunks = _filter_allowed_chunks(ctx, chunks)[: parsed.limit]
            evidence = [_chunk_to_evidence_dict(c, tool_name, step_number, c.semantic_score) for c in chunks]
            summary = f"Semantic search found {len(evidence)} matching excerpt(s)."
            return evidence, summary, AgentToolCallRecord(
                tool_name=tool_name,
                arguments={"query": parsed.query, "limit": parsed.limit},
                result_count=len(evidence),
                status="success" if evidence else "empty",
                summary=summary,
                duration_ms=int((time.perf_counter() - started) * 1000),
                step_number=step_number,
                iteration=iteration,
            )

        if tool_name == "keyword_search":
            parsed = _SearchToolInput.model_validate(safe_args)
            eff_scope, eff_id = _effective_search_scope(ctx, parsed.document_id)
            chunks = retrieval_service.keyword_search(
                db=ctx.db,
                user=ctx.user,
                query=parsed.query,
                settings=ctx.settings,
                limit=parsed.limit,
                scope_type=eff_scope,
                scope_id=eff_id,
            )
            chunks = _filter_allowed_chunks(ctx, chunks)[: parsed.limit]
            evidence = [_chunk_to_evidence_dict(c, tool_name, step_number, c.keyword_score) for c in chunks]
            summary = f"Keyword search found {len(evidence)} matching excerpt(s)."
            return evidence, summary, AgentToolCallRecord(
                tool_name=tool_name,
                arguments={"query": parsed.query, "limit": parsed.limit},
                result_count=len(evidence),
                status="success" if evidence else "empty",
                summary=summary,
                duration_ms=int((time.perf_counter() - started) * 1000),
                step_number=step_number,
                iteration=iteration,
            )

        if tool_name == "hybrid_search":
            parsed = _SearchToolInput.model_validate(safe_args)
            eff_scope, eff_id = _effective_search_scope(ctx, parsed.document_id)
            chunks, counts = retrieval_service.hybrid_search_diverse(
                db=ctx.db,
                user=ctx.user,
                query=parsed.query,
                settings=ctx.settings,
                top_k=parsed.limit,
                scope_type=eff_scope,
                scope_id=eff_id,
            )
            neighbor_added = 0
            if chunks and parsed.limit >= 6:
                before_len = len(chunks)
                chunks = retrieval_service.expand_with_neighbor_chunks(
                    db=ctx.db,
                    user=ctx.user,
                    chunks=chunks,
                    window=1,
                    max_extra=2,
                )
                neighbor_added = max(0, len(chunks) - before_len)
            chunks = _filter_allowed_chunks(ctx, chunks)[: max(parsed.limit, len(chunks))]
            evidence = [_chunk_to_evidence_dict(c, tool_name, step_number, c.hybrid_score) for c in chunks]
            distinct_docs = len({c.document_id for c in chunks})
            summary = (
                f"Diverse hybrid search retrieved {len(evidence)} excerpt(s) across {distinct_docs} document(s) "
                f"(semantic={counts.get('semantic_hits', 0)}, keyword={counts.get('keyword_hits', 0)}"
                + (f", neighbors=+{neighbor_added}" if neighbor_added else "")
                + ")."
            )
            return evidence, summary, AgentToolCallRecord(
                tool_name=tool_name,
                arguments={"query": parsed.query, "limit": parsed.limit},
                result_count=len(evidence),
                status="success" if evidence else "empty",
                summary=summary,
                duration_ms=int((time.perf_counter() - started) * 1000),
                step_number=step_number,
                iteration=iteration,
            )

        if tool_name == "get_document_details":
            parsed = _DocumentDetailsInput.model_validate(safe_args)
            if parsed.document_id is not None:
                if ctx.allowed_document_ids and parsed.document_id not in ctx.allowed_document_ids:
                    raise AgentToolPermissionError("Document is outside the allowed research scope.")
                doc = document_service.get_document(ctx.db, ctx.user, parsed.document_id)
                summary = f"Loaded metadata for '{doc.title}' ({doc.file_type}, {doc.total_pages or '?'} pages)."
                output_summary = (
                    f"Document metadata — Title: {doc.title}; File: {doc.original_filename}; "
                    f"Type: {doc.file_type}; Pages: {doc.total_pages or 'N/A'}; "
                    f"Category: {doc.category or 'Uncategorized'}; Status: {doc.processing_status}."
                )
                count = 1
            else:
                docs = list_scoped_processed_documents(ctx)
                summary = f"Found {len(docs)} processed document(s) in scope."
                doc_lines = [
                    f"{d['title']} ({d['filename']}, {d['file_type']}, {d.get('page_count') or '?'}p)"
                    for d in docs[:10]
                ]
                output_summary = (
                    f"Scoped document inventory ({len(docs)}): " + "; ".join(doc_lines)
                    if doc_lines
                    else "No processed documents found in scope."
                )
                count = len(docs)
            return [], summary, AgentToolCallRecord(
                tool_name=tool_name,
                arguments={"document_id": str(parsed.document_id) if parsed.document_id else None},
                result_count=count,
                status="success" if count else "empty",
                summary=summary,
                duration_ms=int((time.perf_counter() - started) * 1000),
                step_number=step_number,
                iteration=iteration,
                output_summary=output_summary,
            )

        if tool_name == "summarize_document":
            parsed = _SummarizeDocumentInput.model_validate(safe_args)
            if ctx.allowed_document_ids and parsed.document_id not in ctx.allowed_document_ids:
                raise AgentToolPermissionError("Document is outside the allowed research scope.")
            allowed_summary_types = {"short", "detailed", "section_wise", "bullet_points"}
            s_type = parsed.summary_type if parsed.summary_type in allowed_summary_types else "short"
            summary_resp = summarization_service.summarize_documents(
                db=ctx.db,
                user=ctx.user,
                document_ids=[parsed.document_id],
                summary_type=s_type,  # type: ignore[arg-type]
                settings=ctx.settings,
                http_client=ctx.http_client,
            )
            titles_label = ", ".join(summary_resp.document_titles)
            summary = f"Generated {s_type} summary for {titles_label}."
            key_findings = "; ".join(summary_resp.important_findings[:4])
            key_topics = ", ".join(summary_resp.main_topics[:6])
            output_summary = (
                f"Document Summary ({titles_label}): {summary_resp.overview[:500]}"
                + (f" | Main topics: {key_topics}" if key_topics else "")
                + (f" | Key findings: {key_findings[:350]}" if key_findings else "")
            )
            return [], summary, AgentToolCallRecord(
                tool_name=tool_name,
                arguments={"document_id": str(parsed.document_id), "summary_type": s_type},
                result_count=len(summary_resp.main_topics),
                status="success",
                summary=summary,
                duration_ms=int((time.perf_counter() - started) * 1000),
                step_number=step_number,
                iteration=iteration,
                output_summary=output_summary,
            )

        if tool_name == "compare_documents":
            parsed = _CompareDocumentsInput.model_validate(safe_args)
            if ctx.allowed_document_ids:
                allowed_set = set(ctx.allowed_document_ids)
                if any(did not in allowed_set for did in parsed.document_ids):
                    raise AgentToolPermissionError("One or more documents are outside the allowed research scope.")
            comp_resp = comparison_service.compare_documents(
                db=ctx.db,
                user=ctx.user,
                document_ids=parsed.document_ids,
                settings=ctx.settings,
                focus=parsed.focus,
                http_client=ctx.http_client,
            )
            titles_label = " vs ".join(comp_resp.document_titles)
            summary = f"Compared {len(comp_resp.document_titles)} documents with {len(comp_resp.differences)} key differences."
            sims = "; ".join(s.point for s in comp_resp.similarities[:3])
            diffs = "; ".join(d.point for d in comp_resp.differences[:3])
            conflicts = "; ".join(c.point for c in comp_resp.conflicting_information[:3])
            output_summary = (
                f"Document Comparison ({titles_label}): {comp_resp.overview[:350]}"
                + (f" | Similarities: {sims}" if sims else "")
                + (f" | Differences: {diffs}" if diffs else "")
                + (f" | Conflicts: {conflicts}" if conflicts else "")
            )
            return [], summary, AgentToolCallRecord(
                tool_name=tool_name,
                arguments={"document_ids": [str(d) for d in parsed.document_ids], "focus": parsed.focus},
                result_count=len(comp_resp.similarities) + len(comp_resp.differences),
                status="success",
                summary=summary,
                duration_ms=int((time.perf_counter() - started) * 1000),
                step_number=step_number,
                iteration=iteration,
                output_summary=output_summary,
            )

        # tool_name == "retrieve_document_context"
        parsed = _RetrieveContextInput.model_validate(safe_args)
        if ctx.allowed_document_ids and parsed.document_id not in ctx.allowed_document_ids:
            raise AgentToolPermissionError("Document is outside the allowed research scope.")
        docs = document_context_service.load_owned_processed_documents(ctx.db, ctx.user, [parsed.document_id])
        all_doc_chunks = document_context_service.load_ordered_chunks_for_documents(ctx.db, ctx.user, docs)
        # Balanced selection captures intro, high-signal late metrics/limitations, and conclusion instead of opening-only!
        max_chunk_cost = max((len(c.content) + 120 for c in all_doc_chunks), default=600)
        balanced_budget = max(max_chunk_cost * parsed.max_chunks + 120, 2400)
        selected_chunks, cov = document_context_service.select_balanced_chunks(
            db=ctx.db,
            user=ctx.user,
            doc=docs[0],
            query=None,
            max_chars=balanced_budget,
            settings=None,
            all_chunks=all_doc_chunks,
        )
        chunks = selected_chunks[: max(parsed.max_chunks, 1)]
        cov_actual = document_context_service.build_coverage_metadata(all_doc_chunks, chunks, docs)
        evidence = [_chunk_to_evidence_dict(c, tool_name, step_number, 1.0) for c in chunks]
        pages_note = (
            f" pages={cov_actual['analyzed_pages']}" if cov_actual.get("analyzed_pages") else ""
        )
        summary = (
            f"Retrieved {len(evidence)}/{len(all_doc_chunks)} balanced context chunk(s) "
            f"({cov_actual['coverage_pct']}%) from '{docs[0].title}'.{pages_note}"
        )
        return evidence, summary, AgentToolCallRecord(
            tool_name=tool_name,
            arguments={"document_id": str(parsed.document_id), "max_chunks": parsed.max_chunks},
            result_count=len(evidence),
            status="success" if evidence else "empty",
            summary=summary,
            duration_ms=int((time.perf_counter() - started) * 1000),
            step_number=step_number,
            iteration=iteration,
        )

    except AgentToolPermissionError:
        ctx.tool_calls_used = max(0, ctx.tool_calls_used - 1)
        raise
    except (ValidationError, HTTPException) as exc:
        detail = getattr(exc, "detail", str(exc))
        record = AgentToolCallRecord(
            tool_name=tool_name,
            arguments=safe_args,
            result_count=0,
            status="error",
            summary=f"Tool validation/access error: {detail}",
            duration_ms=int((time.perf_counter() - started) * 1000),
            step_number=step_number,
            iteration=iteration,
        )
        return [], record.summary, record
    except Exception as exc:
        record = AgentToolCallRecord(
            tool_name=tool_name,
            arguments=safe_args,
            result_count=0,
            status="error",
            summary=f"Tool execution failed: {exc}",
            duration_ms=int((time.perf_counter() - started) * 1000),
            step_number=step_number,
            iteration=iteration,
        )
        return [], record.summary, record
