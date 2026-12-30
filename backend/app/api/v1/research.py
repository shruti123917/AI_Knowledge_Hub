"""Research Intelligence endpoints for structured multi-document synthesis."""

from uuid import UUID

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.session import get_db
from app.schemas.document import DeleteResponse
from app.schemas.intelligence import ResearchAnalyzeRequest, ResearchReportResponse
from app.services import quota_service, research_service
from app.services.llm_service import LLMServiceError
from app.utils.auth import AuthenticatedUser, get_current_user
from app.utils.rate_limit import limit_llm_requests

router = APIRouter(prefix="/research", tags=["Research Intelligence"])


@router.post(
    "/analyze",
    response_model=ResearchReportResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Generate structured research intelligence report",
)
def analyze_documents(
    payload: ResearchAnalyzeRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    _rate_limit: None = Depends(limit_llm_requests),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ResearchReportResponse:
    """Analyze one or more user-owned documents and persist a grounded research report."""
    quota_service.consume_user_quota(db, current_user, "research", settings)
    try:
        return research_service.analyze_documents(
            db=db,
            user=current_user,
            document_ids=payload.document_ids,
            settings=settings,
            focus=payload.focus,
        )
    except LLMServiceError:
        quota_service.refund_user_quota(db, current_user, "research", settings)
        raise


@router.get(
    "/reports",
    response_model=list[ResearchReportResponse],
    summary="List saved research reports",
)
def list_reports(
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[ResearchReportResponse]:
    """List persisted research intelligence reports owned by the authenticated user."""
    return research_service.list_research_reports(db, current_user)


@router.delete(
    "/reports/{report_id}",
    response_model=DeleteResponse,
    summary="Delete research report",
)
def delete_report(
    report_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DeleteResponse:
    """Delete a persisted user-owned research report."""
    deleted_id = research_service.delete_research_report(db, current_user, report_id)
    return DeleteResponse(id=deleted_id)
