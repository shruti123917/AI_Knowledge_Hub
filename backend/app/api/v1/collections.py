"""Collections CRUD endpoints scoped to the authenticated Supabase user."""

from uuid import UUID

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.collection import (
    CollectionCreate,
    CollectionListResponse,
    CollectionResponse,
    CollectionUpdate,
)
from app.schemas.document import DeleteResponse
from app.services import collection_service
from app.utils.auth import AuthenticatedUser, get_current_user

router = APIRouter(prefix="/collections", tags=["Collections"])


@router.get("", response_model=CollectionListResponse, summary="List user collections")
def list_collections(
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CollectionListResponse:
    """Return all collections owned by the authenticated user."""
    items = collection_service.list_collections(db, current_user)
    return CollectionListResponse(items=items, total=len(items))


@router.post(
    "",
    response_model=CollectionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create collection",
)
def create_collection(
    payload: CollectionCreate,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CollectionResponse:
    """Create a new collection owned by the authenticated user."""
    return collection_service.create_collection(db, current_user, payload)


@router.patch(
    "/{collection_id}",
    response_model=CollectionResponse,
    summary="Update collection",
)
def update_collection(
    collection_id: UUID,
    payload: CollectionUpdate,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CollectionResponse:
    """Update name or description of a user-owned collection."""
    return collection_service.update_collection(db, current_user, collection_id, payload)


@router.delete(
    "/{collection_id}",
    response_model=DeleteResponse,
    summary="Delete collection",
)
def delete_collection(
    collection_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DeleteResponse:
    """Delete a user-owned collection without deleting its documents."""
    deleted_id = collection_service.delete_collection(db, current_user, collection_id)
    return DeleteResponse(id=deleted_id)
