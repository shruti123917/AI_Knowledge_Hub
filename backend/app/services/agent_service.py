"""Orchestration, session persistence, observability, and SSE streaming for the LangGraph Research Agent."""

from collections.abc import Iterator
from datetime import datetime, timezone
import json
import logging
import threading
import time
from typing import Any
from uuid import UUID, uuid4

import httpx
from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.database.session import apply_rls_context
from app.models.entities import Document, StudyMaterial
from app.schemas.agent import (
    AgentContinueRequest,
    AgentEvidenceItem,
    AgentExecutionMetrics,
    AgentExecutionStatus,
    AgentFinalReport,
    AgentPlanStep,
    AgentResearchRequest,
    AgentSessionListResponse,
    AgentSessionResponse,
    AgentSessionSummary,
    AgentStatusResponse,
    AgentTimelineStep,
    AgentToolCallRecord,
    AgentTurnRecord,
)
from app.services.document_service import get_owned_document_record
from app.services.llm_service import LLMServiceError
from app.services.retrieval_service import verify_search_scope
from app.agents.tools import AgentCancelledError
from app.utils.auth import AuthenticatedUser

logger = logging.getLogger(__name__)

_STAGE_DEFINITIONS: list[tuple[str, str, str]] = [
    ("query_understanding", "understanding", "Understanding query"),
    ("research_planning", "planning", "Planning research"),
    ("research_retrieval", "retrieving", "Searching documents"),
    ("evidence_evaluation", "evaluating", "Evaluating evidence"),
    ("research_refinement", "refining", "Refining research"),
    ("report_generation", "synthesizing", "Generating report"),
    ("citation_validation", "validating", "Validating citations"),
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _derive_session_title(query: str) -> str:
    cleaned = " ".join((query or "").split())
    if len(cleaned) <= 68:
        return cleaned or "Research Session"
    cutoff = cleaned.rfind(" ", 0, 65)
    if cutoff < 20:
        cutoff = 65
    return cleaned[:cutoff].rstrip() + "..."


def build_timeline(
    nodes_executed: list[str],
    exec_status: AgentExecutionStatus,
    active_node: str | None = None,
) -> list[AgentTimelineStep]:
    """Build workflow stage timeline statuses from actual executed LangGraph nodes."""
    executed_set = set(nodes_executed)
    is_finished = exec_status in ("completed", "insufficient_evidence")
    steps: list[AgentTimelineStep] = []

    for node_name, stage_key, label in _STAGE_DEFINITIONS:
        if node_name == active_node:
            stage_status = "active"
        elif node_name in executed_set:
            stage_status = "completed"
        elif is_finished and node_name == "research_refinement":
            stage_status = "skipped"
        elif exec_status == "failed" and active_node is None and len(steps) == len(executed_set):
            stage_status = "failed"
        else:
            stage_status = "pending"

        detail = ""
        if node_name in executed_set:
            count = sum(1 for n in nodes_executed if n == node_name)
            detail = f"Executed ({count}x)" if count > 1 else "Completed"
        elif stage_status == "skipped":
            detail = "Initial evidence sufficient"
        elif stage_status == "active":
            detail = "In progress..."

        steps.append(
            AgentTimelineStep(
                stage=stage_key,
                label=label,
                status=stage_status,  # type: ignore[arg-type]
                detail=detail,
            )
        )
    return steps


def _validate_request_scope(
    db: Session,
    user: AuthenticatedUser,
    scope_type: str,
    scope_id: UUID | None,
    document_ids: list[UUID],
) -> tuple[str, UUID | None, list[UUID]]:
    """Verify strict user ownership over every scoped document or collection."""
    apply_rls_context(db, user.id, user.email)

    unique_doc_ids: list[UUID] = []
    seen: set[UUID] = set()
    for did in document_ids:
        if did not in seen:
            seen.add(did)
            get_owned_document_record(db, user, did)
            unique_doc_ids.append(did)

    if unique_doc_ids:
        if len(unique_doc_ids) == 1:
            return "document", unique_doc_ids[0], unique_doc_ids
        return "documents", None, unique_doc_ids

    if scope_type == "document":
        if scope_id is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="scope_id is required when scope_type is 'document'.",
            )
        verify_search_scope(db, user, "document", scope_id)
        return "document", scope_id, [scope_id]

    if scope_type == "collection":
        if scope_id is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="scope_id is required when scope_type is 'collection'.",
            )
        verify_search_scope(db, user, "collection", scope_id)
        return "collection", scope_id, []

    if scope_type == "documents":
        return "all", None, []

    return "all", None, []


def _get_owned_session_record(
    db: Session,
    user: AuthenticatedUser,
    session_id: UUID,
) -> StudyMaterial:
    apply_rls_context(db, user.id, user.email)
    row = db.execute(
        select(StudyMaterial).where(
            StudyMaterial.id == session_id,
            StudyMaterial.user_id == user.id,
            StudyMaterial.material_type == "agent_session",
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Research session not found.",
        )
    return row


def _to_session_response(record: StudyMaterial) -> AgentSessionResponse:
    p = record.payload or {}
    turns = [AgentTurnRecord.model_validate(t) for t in (p.get("turns") or [])]
    updated_raw = p.get("updated_at")
    updated_at = (
        datetime.fromisoformat(updated_raw)
        if isinstance(updated_raw, str)
        else record.created_at
    )
    return AgentSessionResponse(
        session_id=record.id,
        user_id=record.user_id,
        title=str(p.get("title") or "Research Session"),
        scope_type=p.get("scope_type") or "all",
        scope_id=UUID(p["scope_id"]) if p.get("scope_id") else None,
        document_ids=[UUID(str(d)) for d in (p.get("document_ids") or [])],
        status=p.get("status") or record.difficulty or "completed",
        turns=turns,
        created_at=record.created_at,
        updated_at=updated_at,
    )


def _to_session_summary(record: StudyMaterial) -> AgentSessionSummary:
    p = record.payload or {}
    turns = p.get("turns") or []
    latest_query = str(turns[-1].get("query") or "") if turns else str(p.get("title") or "")
    updated_raw = p.get("updated_at")
    updated_at = (
        datetime.fromisoformat(updated_raw)
        if isinstance(updated_raw, str)
        else record.created_at
    )
    return AgentSessionSummary(
        session_id=record.id,
        title=str(p.get("title") or "Research Session"),
        scope_type=p.get("scope_type") or "all",
        scope_id=UUID(p["scope_id"]) if p.get("scope_id") else None,
        document_ids=[UUID(str(d)) for d in (p.get("document_ids") or [])],
        status=p.get("status") or record.difficulty or "completed",
        turns_count=len(turns),
        latest_query=latest_query,
        created_at=record.created_at,
        updated_at=updated_at,
    )


def _build_turn_from_state(
    final_state: dict[str, Any],
    turn_index: int,
    session_id: UUID,
    execution_id: str,
    started_perf: float,
) -> AgentTurnRecord:
    nodes_executed = list(final_state.get("nodes_executed") or [])
    exec_status: AgentExecutionStatus = final_state.get("execution_status") or "completed"  # type: ignore[assignment]
    duration_ms = int((time.perf_counter() - started_perf) * 1000)

    raw_report = final_state.get("final_report")
    report = AgentFinalReport.model_validate(raw_report) if raw_report else None
    tool_calls = [AgentToolCallRecord.model_validate(tc) for tc in (final_state.get("tool_calls") or [])]
    evidence = [AgentEvidenceItem.model_validate(ev) for ev in (final_state.get("evidence_collection") or [])]
    plan = [AgentPlanStep.model_validate(st) for st in (final_state.get("research_plan") or [])]
    llm_errors = list(final_state.get("error_information") or [])
    tool_notes = list(final_state.get("tool_notes") or [])
    eval_summary = dict(final_state.get("relevance_evaluation") or {})
    raw_complexity = str(final_state.get("complexity") or "moderate")
    complexity = raw_complexity if raw_complexity in ("simple", "moderate", "complex") else "moderate"
    if final_state.get("report_only"):
        turn_mode = "synthesize_existing"
    elif final_state.get("prior_context"):
        turn_mode = "followup"
    else:
        turn_mode = "research"

    metrics = AgentExecutionMetrics(
        execution_id=execution_id,
        session_id=session_id,
        nodes_executed=nodes_executed,
        tool_calls_count=len(tool_calls),
        retrieval_count=int(final_state.get("retrieval_count") or len(evidence)),
        iteration_count=int(final_state.get("iteration_count") or 0),
        duration_ms=duration_ms,
        model_used=str(final_state.get("model_used") or ""),
        llm_errors=llm_errors,
        status=exec_status,
    )

    return AgentTurnRecord(
        turn_index=turn_index,
        query=str(final_state.get("research_query") or ""),
        research_objective=str(final_state.get("research_objective") or ""),
        complexity=complexity,  # type: ignore[arg-type]
        mode=turn_mode,  # type: ignore[arg-type]
        subquestions=list(final_state.get("subquestions") or []),
        requires_multi_step=bool(final_state.get("requires_multi_step", True)),
        plan=plan,
        evidence=evidence,
        tool_calls=tool_calls,
        tool_notes=tool_notes,
        evaluation_summary=eval_summary,
        timeline=build_timeline(nodes_executed, exec_status),
        report=report,
        metrics=metrics,
        error_message="; ".join(llm_errors) if exec_status == "failed" and llm_errors else None,
        created_at=datetime.now(timezone.utc),
    )


def _checkpoint_snapshot_from_state(final_state: dict[str, Any]) -> dict[str, Any]:
    """Extract a compact serializable checkpoint snapshot for DB persistence across restarts."""
    report = final_state.get("final_report") or {}
    return {
        "research_query": final_state.get("research_query"),
        "research_objective": final_state.get("research_objective"),
        "complexity": final_state.get("complexity", "moderate"),
        "subquestions": final_state.get("subquestions", []),
        "research_plan": final_state.get("research_plan", []),
        "iteration_count": final_state.get("iteration_count", 0),
        "nodes_executed": final_state.get("nodes_executed", []),
        "search_queries": final_state.get("search_queries", []),
        "missing_information": final_state.get("missing_information", []),
        "contradictions": report.get("contradictions", []),
        "evidence_count": len(final_state.get("evidence_collection") or []),
        "tool_calls_count": len(final_state.get("tool_calls") or []),
        "execution_status": final_state.get("execution_status", "completed"),
        "conclusion": report.get("conclusion", ""),
        "saved_at": _utc_now_iso(),
    }


def _persist_session(
    db: Session,
    user: AuthenticatedUser,
    session_id: UUID,
    title: str,
    scope_type: str,
    scope_id: UUID | None,
    document_ids: list[UUID],
    turns: list[dict[str, Any]],
    exec_status: AgentExecutionStatus,
    checkpoint_snapshot: dict[str, Any],
    existing_record: StudyMaterial | None = None,
) -> StudyMaterial:
    payload = {
        "session_id": str(session_id),
        "title": title,
        "scope_type": scope_type,
        "scope_id": str(scope_id) if scope_id else None,
        "document_ids": [str(d) for d in document_ids],
        "status": exec_status,
        "turns": turns,
        "checkpoint_state": checkpoint_snapshot,
        "updated_at": _utc_now_iso(),
    }
    single_doc_id = document_ids[0] if len(document_ids) == 1 else None

    if existing_record is None:
        record = StudyMaterial(
            id=session_id,
            user_id=user.id,
            document_id=single_doc_id,
            material_type="agent_session",
            difficulty=exec_status,
            payload=payload,
        )
        db.add(record)
    else:
        existing_record.document_id = single_doc_id
        existing_record.difficulty = exec_status
        existing_record.payload = payload
        record = existing_record

    db.commit()
    db.refresh(record)
    return record


def _collect_prior_evidence(
    prior_turns: list[dict[str, Any]] | None,
    allowed_doc_ids: list[UUID],
    max_items: int,
) -> list[dict[str, Any]]:
    """Gather unique, scope-authorized evidence items from prior turns for conversational continuity."""
    allowed_set = {str(d) for d in allowed_doc_ids} if allowed_doc_ids else None
    merged: list[dict[str, Any]] = []
    seen_chunks: set[str] = set()

    for turn in (prior_turns or []):
        for item in (turn.get("evidence") or []):
            if not isinstance(item, dict):
                continue
            cid = str(item.get("chunk_id") or "")
            did = str(item.get("document_id") or "")
            if not cid or cid in seen_chunks:
                continue
            if allowed_set is not None and did not in allowed_set:
                continue
            seen_chunks.add(cid)
            merged.append(dict(item))
            if len(merged) >= max_items:
                break
        if len(merged) >= max_items:
            break

    for source_num, item in enumerate(merged, start=1):
        item["source_number"] = source_num
    return merged


def _build_initial_state(
    user: AuthenticatedUser,
    session_id: UUID,
    execution_id: str,
    query: str,
    scope_type: str,
    scope_id: UUID | None,
    document_ids: list[UUID],
    max_iterations: int,
    prior_turns: list[dict[str, Any]] | None = None,
    reuse_previous_evidence: bool = True,
    report_only: bool = False,
    max_evidence_items: int = 18,
) -> dict[str, Any]:
    prior_context: list[dict[str, Any]] = []
    for turn in (prior_turns or []):
        report = turn.get("report") or {}
        key_findings = [
            str(f.get("finding") or "")
            for f in (report.get("major_findings") or [])[:4]
            if isinstance(f, dict) and f.get("finding")
        ]
        prior_context.append(
            {
                "query": str(turn.get("query") or ""),
                "objective": str(turn.get("research_objective") or ""),
                "conclusion": str(report.get("conclusion") or report.get("executive_summary") or ""),
                "key_findings": key_findings,
                "contradictions": list(report.get("contradictions") or [])[:3],
                "research_gaps": list(report.get("research_gaps") or report.get("unavailable_information") or [])[:3],
            }
        )

    prior_evidence = (
        _collect_prior_evidence(prior_turns, document_ids, max_evidence_items)
        if (reuse_previous_evidence or report_only) and prior_turns
        else []
    )

    return {
        "user_id": str(user.id),
        "research_query": query.strip(),
        "session_id": str(session_id),
        "execution_id": execution_id,
        "scope_type": scope_type,
        "scope_id": str(scope_id) if scope_id else None,
        "document_ids": [str(d) for d in document_ids],
        "prior_context": prior_context,
        "prior_evidence": prior_evidence,
        "reuse_previous_evidence": bool(reuse_previous_evidence or report_only),
        "report_only": bool(report_only),
        "search_queries": [],
        "executed_tool_signatures": [],
        "retrieved_chunks": [],
        "evidence_collection": [],
        "tool_calls": [],
        "tool_notes": [],
        "nodes_executed": [],
        "error_information": [],
        "iteration_count": 0,
        "max_iterations": max_iterations,
        "retrieval_count": 0,
        "no_new_evidence_streak": 0,
        "tool_budget_exhausted": False,
        "execution_status": "running",
    }


def _prepare_graph_execution(
    db: Session,
    user: AuthenticatedUser,
    session_id: UUID,
    execution_id: str,
    query: str,
    scope_type: str,
    scope_id: UUID | None,
    document_ids: list[UUID],
    settings: Settings,
    max_iterations: int,
    prior_turns: list[dict[str, Any]],
    http_client: httpx.Client | None = None,
    reuse_previous_evidence: bool = True,
    report_only: bool = False,
    cancel_event: threading.Event | None = None,
) -> tuple[Any, Any, dict[str, Any], dict[str, Any]]:
    """Build user-scoped tool context, compiled LangGraph workflow, initial state, and run config."""
    from app.agents.graph import build_research_graph, get_shared_checkpointer
    from app.agents.tools import AgentToolContext

    tool_ctx = AgentToolContext(
        db=db,
        user=user,
        settings=settings,
        scope_type=scope_type,
        scope_id=scope_id,
        allowed_document_ids=document_ids,
        http_client=http_client,
        max_tool_calls=settings.AGENT_MAX_TOOL_CALLS,
        cancel_event=cancel_event,
    )
    compiled_graph = build_research_graph(tool_ctx=tool_ctx, checkpointer=get_shared_checkpointer())
    initial_state = _build_initial_state(
        user=user,
        session_id=session_id,
        execution_id=execution_id,
        query=query,
        scope_type=scope_type,
        scope_id=scope_id,
        document_ids=document_ids,
        max_iterations=max_iterations,
        prior_turns=prior_turns,
        reuse_previous_evidence=reuse_previous_evidence,
        report_only=report_only,
        max_evidence_items=settings.AGENT_MAX_EVIDENCE_ITEMS,
    )
    run_config = {
        "configurable": {"thread_id": f"{user.id}:{session_id}:{execution_id}"},
        "recursion_limit": 24,
    }
    return tool_ctx, compiled_graph, initial_state, run_config


def _extract_partial_turn_fields(compiled_graph: Any, run_config: dict[str, Any]) -> dict[str, Any]:
    """Preserve already-collected evidence, plan, and tool records when a run is interrupted or quota-blocked."""
    try:
        snapshot = compiled_graph.get_state(run_config)
        values = dict(getattr(snapshot, "values", None) or {})
    except Exception:
        return {}
    partial_evidence = list(values.get("evidence_collection") or [])
    partial_plan = list(values.get("research_plan") or [])
    partial_tools = list(values.get("tool_calls") or [])
    return {
        "evidence": [AgentEvidenceItem.model_validate(e) for e in partial_evidence if isinstance(e, dict) and e.get("chunk_id") and e.get("document_id")],
        "research_plan": [AgentPlanStep.model_validate(s) for s in partial_plan if isinstance(s, dict) and s.get("title")],
        "tool_calls": [AgentToolCallRecord.model_validate(t) for t in partial_tools if isinstance(t, dict) and t.get("tool_name")],
        "nodes_executed": list(values.get("nodes_executed") or []),
        "research_objective": str(values.get("research_objective") or ""),
        "complexity": str(values.get("complexity") or "moderate"),
        "subquestions": list(values.get("subquestions") or []),
    }


def _execute_turn(
    db: Session,
    user: AuthenticatedUser,
    query: str,
    scope_type: str,
    scope_id: UUID | None,
    document_ids: list[UUID],
    settings: Settings,
    max_iterations_override: int | None = None,
    existing_record: StudyMaterial | None = None,
    http_client: httpx.Client | None = None,
    reuse_previous_evidence: bool = True,
    report_only: bool = False,
) -> AgentSessionResponse:
    session_id = existing_record.id if existing_record else uuid4()
    execution_id = str(uuid4())
    started = time.perf_counter()
    max_iters = max_iterations_override or settings.AGENT_MAX_ITERATIONS

    existing_payload = (existing_record.payload if existing_record else {}) or {}
    prior_turns = list(existing_payload.get("turns") or [])
    title = str(existing_payload.get("title") or _derive_session_title(query))

    tool_ctx, compiled_graph, initial_state, run_config = _prepare_graph_execution(
        db=db,
        user=user,
        session_id=session_id,
        execution_id=execution_id,
        query=query,
        scope_type=scope_type,
        scope_id=scope_id,
        document_ids=document_ids,
        settings=settings,
        max_iterations=max_iters,
        prior_turns=prior_turns,
        http_client=http_client,
        reuse_previous_evidence=reuse_previous_evidence,
        report_only=report_only,
    )

    try:
        final_state = compiled_graph.invoke(initial_state, config=run_config)
    except LLMServiceError as exc:
        logger.warning("Research agent interrupted by LLM error for session %s: %s", session_id, exc)
        partial = _extract_partial_turn_fields(compiled_graph, run_config)
        partial_nodes = partial.get("nodes_executed") or []
        failed_turn = AgentTurnRecord(
            turn_index=len(prior_turns) + 1,
            query=query.strip(),
            research_objective=partial.get("research_objective") or query.strip(),
            complexity=partial.get("complexity") or "moderate",  # type: ignore[arg-type]
            subquestions=partial.get("subquestions") or [],
            plan=partial.get("research_plan") or [],
            evidence=partial.get("evidence") or [],
            tool_calls=partial.get("tool_calls") or [],
            timeline=build_timeline(partial_nodes, "failed"),
            metrics=AgentExecutionMetrics(
                execution_id=execution_id,
                session_id=session_id,
                nodes_executed=partial_nodes,
                tool_calls_count=tool_ctx.tool_calls_used,
                duration_ms=int((time.perf_counter() - started) * 1000),
                llm_errors=[str(exc)],
                status="failed",
            ),
            error_message=str(exc),
            created_at=datetime.now(timezone.utc),
        )
        prior_turns.append(failed_turn.model_dump(mode="json"))
        _persist_session(
            db=db,
            user=user,
            session_id=session_id,
            title=title,
            scope_type=scope_type,
            scope_id=scope_id,
            document_ids=document_ids,
            turns=prior_turns,
            exec_status="failed",
            checkpoint_snapshot={
                "error": str(exc),
                "execution_status": "failed",
                "nodes_executed": partial_nodes,
                "saved_at": _utc_now_iso(),
            },
            existing_record=existing_record,
        )
        raise

    turn = _build_turn_from_state(
        final_state=final_state,
        turn_index=len(prior_turns) + 1,
        session_id=session_id,
        execution_id=execution_id,
        started_perf=started,
    )
    prior_turns.append(turn.model_dump(mode="json"))
    snapshot = _checkpoint_snapshot_from_state(final_state)

    logger.info(
        "Agent execution %s finished (session=%s status=%s nodes=%s iterations=%s tools=%s duration_ms=%s)",
        execution_id,
        session_id,
        turn.metrics.status,
        ",".join(turn.metrics.nodes_executed),
        turn.metrics.iteration_count,
        turn.metrics.tool_calls_count,
        turn.metrics.duration_ms,
    )

    saved = _persist_session(
        db=db,
        user=user,
        session_id=session_id,
        title=title,
        scope_type=scope_type,
        scope_id=scope_id,
        document_ids=document_ids,
        turns=prior_turns,
        exec_status=turn.metrics.status,
        checkpoint_snapshot=snapshot,
        existing_record=existing_record,
    )
    return _to_session_response(saved)


def start_research_session(
    db: Session,
    user: AuthenticatedUser,
    payload: AgentResearchRequest,
    settings: Settings,
    http_client: httpx.Client | None = None,
) -> AgentSessionResponse:
    """Create and execute a new multi-step LangGraph research session."""
    scope_type, scope_id, document_ids = _validate_request_scope(
        db=db,
        user=user,
        scope_type=payload.scope_type,
        scope_id=payload.scope_id,
        document_ids=payload.document_ids,
    )
    return _execute_turn(
        db=db,
        user=user,
        query=payload.query,
        scope_type=scope_type,
        scope_id=scope_id,
        document_ids=document_ids,
        settings=settings,
        max_iterations_override=payload.max_iterations,
        http_client=http_client,
    )


def continue_research_session(
    db: Session,
    user: AuthenticatedUser,
    session_id: UUID,
    payload: AgentContinueRequest,
    settings: Settings,
    http_client: httpx.Client | None = None,
) -> AgentSessionResponse:
    """Continue an existing user-owned research session with follow-up context."""
    record = _get_owned_session_record(db, user, session_id)
    p = record.payload or {}
    existing_doc_ids = [UUID(str(d)) for d in (p.get("document_ids") or [])]
    requested_doc_ids = payload.document_ids if payload.document_ids is not None else existing_doc_ids

    scope_type, scope_id, document_ids = _validate_request_scope(
        db=db,
        user=user,
        scope_type=p.get("scope_type") or "all",
        scope_id=UUID(p["scope_id"]) if p.get("scope_id") else None,
        document_ids=requested_doc_ids,
    )
    return _execute_turn(
        db=db,
        user=user,
        query=payload.query,
        scope_type=scope_type,
        scope_id=scope_id,
        document_ids=document_ids,
        settings=settings,
        max_iterations_override=payload.max_iterations,
        existing_record=record,
        http_client=http_client,
        reuse_previous_evidence=payload.reuse_previous_evidence,
        report_only=payload.report_only,
    )


def stream_research_session(
    db: Session,
    user: AuthenticatedUser,
    payload: AgentResearchRequest,
    settings: Settings,
    session_id: UUID | None = None,
    http_client: httpx.Client | None = None,
    reuse_previous_evidence: bool = True,
    report_only: bool = False,
    cancel_event: threading.Event | None = None,
) -> Iterator[str]:
    """Yield genuine Server-Sent Events (SSE) tracking live LangGraph node updates."""
    existing_record = (
        _get_owned_session_record(db, user, session_id) if session_id is not None else None
    )
    existing_payload = (existing_record.payload if existing_record else {}) or {}

    if existing_record is not None:
        raw_doc_ids = (
            payload.document_ids
            if payload.document_ids
            else [UUID(str(d)) for d in (existing_payload.get("document_ids") or [])]
        )
        scope_type, scope_id, document_ids = _validate_request_scope(
            db=db,
            user=user,
            scope_type=existing_payload.get("scope_type") or "all",
            scope_id=UUID(existing_payload["scope_id"]) if existing_payload.get("scope_id") else None,
            document_ids=raw_doc_ids,
        )
    else:
        scope_type, scope_id, document_ids = _validate_request_scope(
            db=db,
            user=user,
            scope_type=payload.scope_type,
            scope_id=payload.scope_id,
            document_ids=payload.document_ids,
        )

    effective_session_id = existing_record.id if existing_record else uuid4()
    execution_id = str(uuid4())
    started = time.perf_counter()
    max_iters = payload.max_iterations or settings.AGENT_MAX_ITERATIONS
    prior_turns = list(existing_payload.get("turns") or [])
    title = str(existing_payload.get("title") or _derive_session_title(payload.query))

    tool_ctx, compiled_graph, initial_state, run_config = _prepare_graph_execution(
        db=db,
        user=user,
        session_id=effective_session_id,
        execution_id=execution_id,
        query=payload.query,
        scope_type=scope_type,
        scope_id=scope_id,
        document_ids=document_ids,
        settings=settings,
        max_iterations=max_iters,
        prior_turns=prior_turns,
        http_client=http_client,
        reuse_previous_evidence=reuse_previous_evidence,
        report_only=report_only,
        cancel_event=cancel_event,
    )

    def _format_sse(event_name: str, data_obj: dict[str, Any]) -> str:
        return f"event: {event_name}\ndata: {json.dumps(data_obj)}\n\n"

    nodes_seen: list[str] = []
    yield _format_sse(
        "progress",
        {
            "session_id": str(effective_session_id),
            "execution_id": execution_id,
            "node": "starting",
            "current_stage": "understanding",
            "iteration_count": 0,
            "max_iterations": max_iters,
            "timeline": [s.model_dump(mode="json") for s in build_timeline([], "running", active_node="query_understanding")],
            "nodes_executed": [],
        },
    )

    try:
        for update in compiled_graph.stream(initial_state, config=run_config, stream_mode="updates"):
            if cancel_event is not None and cancel_event.is_set():
                raise AgentCancelledError("Research execution cancelled by client disconnect.")
            if not isinstance(update, dict):
                continue
            for node_name, node_output in update.items():
                nodes_seen.append(node_name)
                out = node_output if isinstance(node_output, dict) else {}
                next_active = {
                    "query_understanding": "research_planning",
                    "research_planning": "report_generation" if (report_only and initial_state.get("prior_evidence")) else "research_retrieval",
                    "research_retrieval": "evidence_evaluation",
                    "research_refinement": "research_retrieval",
                    "report_generation": "citation_validation",
                }.get(node_name)
                if node_name == "evidence_evaluation":
                    eval_out = out.get("relevance_evaluation") or {}
                    iters = int(out.get("iteration_count") or 0)
                    next_active = (
                        "report_generation"
                        if bool(eval_out.get("sufficient")) or iters >= max_iters
                        else "research_refinement"
                    )

                event_payload: dict[str, Any] = {
                    "session_id": str(effective_session_id),
                    "execution_id": execution_id,
                    "node": node_name,
                    "current_stage": next_active or node_name,
                    "nodes_executed": list(nodes_seen),
                    "max_iterations": max_iters,
                    "timeline": [
                        s.model_dump(mode="json")
                        for s in build_timeline(nodes_seen, "running", active_node=next_active)
                    ],
                }
                if "research_objective" in out:
                    event_payload["research_objective"] = out.get("research_objective")
                if "complexity" in out:
                    event_payload["complexity"] = out.get("complexity")
                if "subquestions" in out:
                    event_payload["subquestions"] = out.get("subquestions")
                if "research_plan" in out:
                    event_payload["plan"] = out.get("research_plan")
                if "evidence_collection" in out:
                    event_payload["evidence_count"] = len(out.get("evidence_collection") or [])
                if "tool_calls" in out and out.get("tool_calls"):
                    event_payload["tool_calls"] = out.get("tool_calls")
                if "iteration_count" in out:
                    event_payload["iteration_count"] = out.get("iteration_count")
                if "relevance_evaluation" in out:
                    event_payload["evaluation"] = out.get("relevance_evaluation")

                yield _format_sse("progress", event_payload)

        snapshot_tuple = compiled_graph.get_state(run_config)
        final_state = dict(snapshot_tuple.values)
        turn = _build_turn_from_state(
            final_state=final_state,
            turn_index=len(prior_turns) + 1,
            session_id=effective_session_id,
            execution_id=execution_id,
            started_perf=started,
        )
        prior_turns.append(turn.model_dump(mode="json"))
        saved = _persist_session(
            db=db,
            user=user,
            session_id=effective_session_id,
            title=title,
            scope_type=scope_type,
            scope_id=scope_id,
            document_ids=document_ids,
            turns=prior_turns,
            exec_status=turn.metrics.status,
            checkpoint_snapshot=_checkpoint_snapshot_from_state(final_state),
            existing_record=existing_record,
        )
        session_resp = _to_session_response(saved)
        yield _format_sse("complete", session_resp.model_dump(mode="json"))
    except AgentCancelledError:
        logger.info(
            "SSE research agent cancelled by client (session=%s, nodes=%s, tools=%s).",
            effective_session_id,
            ",".join(nodes_seen),
            tool_ctx.tool_calls_used,
        )
        partial = _extract_partial_turn_fields(compiled_graph, run_config)
        cancelled_turn = AgentTurnRecord(
            turn_index=len(prior_turns) + 1,
            query=payload.query.strip(),
            research_objective=partial.get("research_objective") or payload.query.strip(),
            complexity=partial.get("complexity") or "moderate",  # type: ignore[arg-type]
            subquestions=partial.get("subquestions") or [],
            plan=partial.get("research_plan") or [],
            evidence=partial.get("evidence") or [],
            tool_calls=partial.get("tool_calls") or [],
            timeline=build_timeline(nodes_seen, "failed"),
            metrics=AgentExecutionMetrics(
                execution_id=execution_id,
                session_id=effective_session_id,
                nodes_executed=list(nodes_seen),
                tool_calls_count=tool_ctx.tool_calls_used,
                duration_ms=int((time.perf_counter() - started) * 1000),
                llm_errors=["Research run cancelled by user."],
                status="failed",
            ),
            error_message="Research run cancelled by user.",
            created_at=datetime.now(timezone.utc),
        )
        prior_turns.append(cancelled_turn.model_dump(mode="json"))
        try:
            _persist_session(
                db=db,
                user=user,
                session_id=effective_session_id,
                title=title,
                scope_type=scope_type,
                scope_id=scope_id,
                document_ids=document_ids,
                turns=prior_turns,
                exec_status="failed",
                checkpoint_snapshot={"cancelled": True, "nodes_executed": nodes_seen, "execution_status": "failed", "saved_at": _utc_now_iso()},
                existing_record=existing_record,
            )
        except Exception:
            db.rollback()
        yield _format_sse(
            "error",
            {"detail": "Research run cancelled by user.", "status_code": 499, "session_id": str(effective_session_id), "cancelled": True},
        )
    except LLMServiceError as exc:
        logger.warning("SSE research agent error (session=%s): %s", effective_session_id, exc)
        partial = _extract_partial_turn_fields(compiled_graph, run_config)
        failed_turn = AgentTurnRecord(
            turn_index=len(prior_turns) + 1,
            query=payload.query.strip(),
            research_objective=partial.get("research_objective") or payload.query.strip(),
            complexity=partial.get("complexity") or "moderate",  # type: ignore[arg-type]
            subquestions=partial.get("subquestions") or [],
            plan=partial.get("research_plan") or [],
            evidence=partial.get("evidence") or [],
            tool_calls=partial.get("tool_calls") or [],
            timeline=build_timeline(nodes_seen, "failed"),
            metrics=AgentExecutionMetrics(
                execution_id=execution_id,
                session_id=effective_session_id,
                nodes_executed=list(nodes_seen),
                tool_calls_count=tool_ctx.tool_calls_used,
                duration_ms=int((time.perf_counter() - started) * 1000),
                llm_errors=[str(exc)],
                status="failed",
            ),
            error_message=str(exc),
            created_at=datetime.now(timezone.utc),
        )
        prior_turns.append(failed_turn.model_dump(mode="json"))
        try:
            _persist_session(
                db=db,
                user=user,
                session_id=effective_session_id,
                title=title,
                scope_type=scope_type,
                scope_id=scope_id,
                document_ids=document_ids,
                turns=prior_turns,
                exec_status="failed",
                checkpoint_snapshot={"error": str(exc), "nodes_executed": nodes_seen, "execution_status": "failed", "saved_at": _utc_now_iso()},
                existing_record=existing_record,
            )
        except Exception:
            db.rollback()
        yield _format_sse(
            "error",
            {"detail": str(exc), "status_code": exc.status_code, "session_id": str(effective_session_id)},
        )
    except Exception as exc:
        logger.exception("Unexpected SSE research agent failure (session=%s).", effective_session_id)
        yield _format_sse(
            "error",
            {"detail": f"Research agent execution failed: {exc}", "status_code": 500, "session_id": str(effective_session_id)},
        )


def list_sessions(db: Session, user: AuthenticatedUser) -> AgentSessionListResponse:
    """List all LangGraph research sessions owned by `user`, newest first."""
    apply_rls_context(db, user.id, user.email)
    rows = db.execute(
        select(StudyMaterial)
        .where(
            StudyMaterial.user_id == user.id,
            StudyMaterial.material_type == "agent_session",
        )
        .order_by(StudyMaterial.created_at.desc())
    ).scalars().all()
    items = [_to_session_summary(row) for row in rows]
    items.sort(key=lambda s: s.updated_at, reverse=True)
    return AgentSessionListResponse(items=items, total=len(items))


def get_session(
    db: Session,
    user: AuthenticatedUser,
    session_id: UUID,
) -> AgentSessionResponse:
    """Return full details of a user-owned research session."""
    record = _get_owned_session_record(db, user, session_id)
    return _to_session_response(record)


def get_session_status(
    db: Session,
    user: AuthenticatedUser,
    session_id: UUID,
) -> AgentStatusResponse:
    """Return latest execution status and workflow timeline for a user-owned session."""
    record = _get_owned_session_record(db, user, session_id)
    resp = _to_session_response(record)
    if not resp.turns:
        return AgentStatusResponse(
            session_id=resp.session_id,
            status=resp.status,
            current_stage=None,
            iteration_count=0,
            nodes_executed=[],
            timeline=build_timeline([], resp.status),
            updated_at=resp.updated_at,
        )

    latest = resp.turns[-1]
    nodes = latest.metrics.nodes_executed
    current_stage = nodes[-1] if nodes else None
    return AgentStatusResponse(
        session_id=resp.session_id,
        status=latest.metrics.status,
        current_stage=current_stage,
        iteration_count=latest.metrics.iteration_count,
        nodes_executed=nodes,
        timeline=latest.timeline,
        error_message=latest.error_message,
        updated_at=resp.updated_at,
    )


def delete_session(
    db: Session,
    user: AuthenticatedUser,
    session_id: UUID,
) -> UUID:
    """Delete a user-owned research session."""
    record = _get_owned_session_record(db, user, session_id)
    db.delete(record)
    db.commit()
    return session_id
