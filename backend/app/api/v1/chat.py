"""RAG question-answering and chat session history endpoints."""

from uuid import UUID

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.session import get_db
from app.schemas.chat import (
    ChatAskRequest,
    ChatAskResponse,
    ChatSessionCreate,
    ChatSessionDetailResponse,
    ChatSessionListResponse,
    ChatSessionResponse,
)
from app.schemas.document import DeleteResponse
from app.services import quota_service, rag_service
from app.services.llm_service import LLMServiceError
from app.utils.auth import AuthenticatedUser, get_current_user
from app.utils.rate_limit import limit_llm_requests

router = APIRouter(prefix="/chat", tags=["AI Chat"])


@router.post("/ask", response_model=ChatAskResponse, summary="Ask a grounded question")
def ask_question(
    payload: ChatAskRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    _rate_limit: None = Depends(limit_llm_requests),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ChatAskResponse:
    """Retrieve relevant chunks, generate a grounded answer, and persist history."""
    quota_service.consume_user_quota(db, current_user, "chat", settings)
    try:
        return rag_service.ask_question(
            db=db,
            user=current_user,
            payload=payload,
            settings=settings,
        )
    except LLMServiceError:
        quota_service.refund_user_quota(db, current_user, "chat", settings)
        raise


@router.get("/sessions", response_model=ChatSessionListResponse, summary="List chat sessions")
def list_sessions(
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ChatSessionListResponse:
    """List all chat sessions owned by the authenticated user."""
    return rag_service.list_sessions(db, current_user)


@router.post(
    "/sessions",
    response_model=ChatSessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create chat session",
)
def create_session(
    payload: ChatSessionCreate,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ChatSessionResponse:
    """Create a new chat session scoped to all documents, one document, or a collection."""
    return rag_service.create_session(db, current_user, payload)


@router.get(
    "/sessions/{session_id}",
    response_model=ChatSessionDetailResponse,
    summary="Get chat session messages",
)
def get_session(
    session_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ChatSessionDetailResponse:
    """Return a user-owned chat session and its ordered conversation messages."""
    return rag_service.get_session_detail(db, current_user, session_id)


@router.delete(
    "/sessions/{session_id}",
    response_model=DeleteResponse,
    summary="Delete chat session",
)
def delete_session(
    session_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DeleteResponse:
    """Delete a user-owned chat session and all its messages."""
    deleted_id = rag_service.delete_session(db, current_user, session_id)
    return DeleteResponse(id=deleted_id)
