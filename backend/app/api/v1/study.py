"""AI Study Mode endpoints: generate MCQs, flashcards, questions, grade quizzes, and track mastery."""

from uuid import UUID

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.session import get_db
from app.schemas.document import DeleteResponse
from app.schemas.intelligence import (
    FlashcardProgressRequest,
    StudyGenerateRequest,
    StudyGradeRequest,
    StudyGradeResponse,
    StudyMaterialResponse,
)
from app.services import quota_service, study_service
from app.services.llm_service import LLMServiceError
from app.utils.auth import AuthenticatedUser, get_current_user
from app.utils.rate_limit import limit_llm_requests

router = APIRouter(prefix="/study", tags=["Study Mode"])


@router.post(
    "/generate",
    response_model=StudyMaterialResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Generate study materials from documents",
)
def generate_study_material(
    payload: StudyGenerateRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    _rate_limit: None = Depends(limit_llm_requests),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> StudyMaterialResponse:
    """Generate and persist grounded MCQs, flashcards, important questions, or a practice quiz."""
    quota_service.consume_user_quota(db, current_user, "study", settings)
    try:
        return study_service.generate_study_material(
            db=db,
            user=current_user,
            payload=payload,
            settings=settings,
        )
    except LLMServiceError:
        quota_service.refund_user_quota(db, current_user, "study", settings)
        raise


@router.post("/grade", response_model=StudyGradeResponse, summary="Grade a practice quiz")
def grade_quiz(
    payload: StudyGradeRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> StudyGradeResponse:
    """Grade answers against a persisted MCQ/Quiz record and save the score."""
    return study_service.grade_study_quiz(db, current_user, payload)


@router.get(
    "/materials",
    response_model=list[StudyMaterialResponse],
    summary="List saved study materials",
)
def list_materials(
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[StudyMaterialResponse]:
    """List persisted study materials owned by the authenticated user."""
    return study_service.list_user_study_materials(db, current_user)


@router.patch(
    "/materials/{material_id}/flashcards",
    response_model=StudyMaterialResponse,
    summary="Update flashcard mastery statuses",
)
def update_flashcards(
    material_id: UUID,
    payload: FlashcardProgressRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> StudyMaterialResponse:
    """Persist known / needs_revision statuses for user-owned flashcards."""
    return study_service.update_flashcard_progress(db, current_user, material_id, payload)


@router.delete(
    "/materials/{material_id}",
    response_model=DeleteResponse,
    summary="Delete study material",
)
def delete_material(
    material_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DeleteResponse:
    """Delete a persisted user-owned study material."""
    deleted_id = study_service.delete_user_study_material(db, current_user, material_id)
    return DeleteResponse(id=deleted_id)
