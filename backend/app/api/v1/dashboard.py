"""Dashboard metrics endpoints scoped to the authenticated user."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.dashboard import DashboardSummaryResponse
from app.services import document_service
from app.utils.auth import AuthenticatedUser, get_current_user

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


@router.get("/summary", response_model=DashboardSummaryResponse, summary="Get dashboard summary")
def get_dashboard_summary(
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DashboardSummaryResponse:
    """Return real document counts, collection count, category distribution, and recent documents."""
    return document_service.get_dashboard_summary(db, current_user)
