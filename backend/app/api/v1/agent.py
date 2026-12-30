"""LangGraph Research Agent API endpoints including SSE progress streaming and session management."""

import asyncio
import queue
import threading
from uuid import UUID

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.session import get_db
from app.schemas.agent import (
    AgentContinueRequest,
    AgentResearchRequest,
    AgentSessionListResponse,
    AgentSessionResponse,
    AgentStatusResponse,
)
from app.schemas.document import DeleteResponse
from app.services import agent_service, quota_service
from app.services.llm_service import LLMServiceError
from app.utils.auth import AuthenticatedUser, get_current_user
from app.utils.rate_limit import limit_agent_requests

router = APIRouter(prefix="/agent", tags=["AI Research Agent"])

_STREAM_SENTINEL = object()


async def _stream_with_disconnect_cancel(
    request: Request,
    sync_iterator_factory,
    cancel_event: threading.Event,
    on_finish=None,
):
    """Run a sync SSE generator in a worker thread and set `cancel_event` immediately on client disconnect."""
    out_queue: queue.Queue = queue.Queue()

    def _producer() -> None:
        try:
            for chunk in sync_iterator_factory():
                if cancel_event.is_set():
                    break
                out_queue.put(chunk)
        except Exception as exc:
            out_queue.put(exc)
        finally:
            if on_finish is not None:
                on_finish()
            out_queue.put(_STREAM_SENTINEL)

    worker = threading.Thread(target=_producer, daemon=True)
    worker.start()

    try:
        while True:
            if await request.is_disconnected():
                cancel_event.set()
                break
            try:
                item = out_queue.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.05)
                continue
            if item is _STREAM_SENTINEL:
                break
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        cancel_event.set()
        worker.join(timeout=1.0)


@router.post(
    "/research",
    response_model=AgentSessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Run multi-step LangGraph research agent",
)
def start_research(
    payload: AgentResearchRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    _rate_limit: None = Depends(limit_agent_requests),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AgentSessionResponse:
    """Execute a new multi-step research session and persist results + citations."""
    quota_service.consume_user_quota(db, current_user, "agent", settings)
    try:
        with quota_service.agent_execution_slot(current_user.id, settings):
            return agent_service.start_research_session(
                db=db,
                user=current_user,
                payload=payload,
                settings=settings,
            )
    except LLMServiceError:
        quota_service.refund_user_quota(db, current_user, "agent", settings)
        raise


@router.post(
    "/research/stream",
    summary="Stream LangGraph research workflow progress via SSE",
)
async def stream_research(
    request: Request,
    payload: AgentResearchRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    _rate_limit: None = Depends(limit_agent_requests),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> StreamingResponse:
    """Execute research workflow and stream live node updates over Server-Sent Events with disconnect cancel."""
    quota_service.acquire_agent_slot(current_user.id, settings)
    try:
        quota_service.consume_user_quota(db, current_user, "agent", settings)
    except Exception:
        quota_service.release_agent_slot(current_user.id)
        raise

    cancel_event = threading.Event()
    iterator = _stream_with_disconnect_cancel(
        request=request,
        sync_iterator_factory=lambda: agent_service.stream_research_session(
            db=db,
            user=current_user,
            payload=payload,
            settings=settings,
            cancel_event=cancel_event,
        ),
        cancel_event=cancel_event,
        on_finish=lambda: quota_service.release_agent_slot(current_user.id),
    )
    return StreamingResponse(
        iterator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/sessions",
    response_model=AgentSessionListResponse,
    summary="List research agent sessions",
)
def list_sessions(
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AgentSessionListResponse:
    """List all research sessions owned by the authenticated user."""
    return agent_service.list_sessions(db=db, user=current_user)


@router.get(
    "/sessions/{session_id}",
    response_model=AgentSessionResponse,
    summary="Get research session detail",
)
def get_session(
    session_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AgentSessionResponse:
    """Retrieve a user-owned research session with its plans, evidence, reports, and citations."""
    return agent_service.get_session(db=db, user=current_user, session_id=session_id)


@router.post(
    "/sessions/{session_id}/continue",
    response_model=AgentSessionResponse,
    summary="Continue a research session",
)
def continue_session(
    session_id: UUID,
    payload: AgentContinueRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    _rate_limit: None = Depends(limit_agent_requests),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AgentSessionResponse:
    """Run a follow-up research query inside an existing user-owned session."""
    quota_service.consume_user_quota(db, current_user, "agent", settings)
    try:
        with quota_service.agent_execution_slot(current_user.id, settings):
            return agent_service.continue_research_session(
                db=db,
                user=current_user,
                session_id=session_id,
                payload=payload,
                settings=settings,
            )
    except LLMServiceError:
        quota_service.refund_user_quota(db, current_user, "agent", settings)
        raise


@router.post(
    "/sessions/{session_id}/continue/stream",
    summary="Stream follow-up research turn via SSE",
)
async def stream_continue_session(
    request: Request,
    session_id: UUID,
    payload: AgentContinueRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    _rate_limit: None = Depends(limit_agent_requests),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> StreamingResponse:
    """Continue an existing research session while streaming live LangGraph node updates with disconnect cancel."""
    quota_service.acquire_agent_slot(current_user.id, settings)
    try:
        quota_service.consume_user_quota(db, current_user, "agent", settings)
    except Exception:
        quota_service.release_agent_slot(current_user.id)
        raise

    req = AgentResearchRequest(
        query=payload.query,
        scope_type="all",
        document_ids=payload.document_ids or [],
        max_iterations=payload.max_iterations,
    )
    cancel_event = threading.Event()
    iterator = _stream_with_disconnect_cancel(
        request=request,
        sync_iterator_factory=lambda: agent_service.stream_research_session(
            db=db,
            user=current_user,
            payload=req,
            settings=settings,
            session_id=session_id,
            reuse_previous_evidence=payload.reuse_previous_evidence,
            report_only=payload.report_only,
            cancel_event=cancel_event,
        ),
        cancel_event=cancel_event,
        on_finish=lambda: quota_service.release_agent_slot(current_user.id),
    )
    return StreamingResponse(
        iterator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/sessions/{session_id}/status",
    response_model=AgentStatusResponse,
    summary="Get research session execution status",
)
def get_session_status(
    session_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AgentStatusResponse:
    """Return latest workflow stage timeline and status for a user-owned session."""
    return agent_service.get_session_status(db=db, user=current_user, session_id=session_id)


@router.delete(
    "/sessions/{session_id}",
    response_model=DeleteResponse,
    summary="Delete research session",
)
def delete_session(
    session_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DeleteResponse:
    """Delete a user-owned research session."""
    deleted_id = agent_service.delete_session(db=db, user=current_user, session_id=session_id)
    return DeleteResponse(id=deleted_id)
