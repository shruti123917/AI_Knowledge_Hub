"""Database operations for user-owned collections."""

from uuid import UUID

from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database.session import apply_rls_context
from app.models.entities import Collection, Document
from app.schemas.collection import CollectionCreate, CollectionResponse, CollectionUpdate
from app.utils.auth import AuthenticatedUser


def _to_collection_response(collection: Collection, document_count: int = 0) -> CollectionResponse:
    return CollectionResponse(
        id=collection.id,
        user_id=collection.user_id,
        name=collection.name,
        description=collection.description,
        document_count=int(document_count),
        created_at=collection.created_at,
    )


def list_collections(db: Session, user: AuthenticatedUser) -> list[CollectionResponse]:
    """Return all collections belonging to the authenticated user with document counts."""
    apply_rls_context(db, user.id, user.email)

    stmt = (
        select(Collection, func.count(Document.id).label("document_count"))
        .outerjoin(
            Document,
            (Document.collection_id == Collection.id) & (Document.user_id == user.id),
        )
        .where(Collection.user_id == user.id)
        .group_by(Collection.id)
        .order_by(Collection.created_at.desc())
    )
    rows = db.execute(stmt).all()
    return [_to_collection_response(col, count) for col, count in rows]


def create_collection(
    db: Session,
    user: AuthenticatedUser,
    payload: CollectionCreate,
) -> CollectionResponse:
    """Create a new collection owned by the authenticated user."""
    apply_rls_context(db, user.id, user.email)

    existing = db.execute(
        select(Collection).where(
            Collection.user_id == user.id,
            func.lower(Collection.name) == payload.name.lower(),
        )
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"A collection named '{payload.name}' already exists.",
        )

    collection = Collection(
        user_id=user.id,
        name=payload.name,
        description=payload.description,
    )
    db.add(collection)
    db.commit()
    db.refresh(collection)
    return _to_collection_response(collection, 0)


def get_owned_collection(
    db: Session,
    user: AuthenticatedUser,
    collection_id: UUID,
) -> Collection:
    """Fetch a collection ensuring ownership by the authenticated user."""
    apply_rls_context(db, user.id, user.email)

    collection = db.execute(
        select(Collection).where(
            Collection.id == collection_id,
            Collection.user_id == user.id,
        )
    ).scalar_one_or_none()

    if collection is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Collection not found.",
        )
    return collection


def update_collection(
    db: Session,
    user: AuthenticatedUser,
    collection_id: UUID,
    payload: CollectionUpdate,
) -> CollectionResponse:
    """Update a collection owned by the authenticated user."""
    collection = get_owned_collection(db, user, collection_id)

    if "name" in payload.model_fields_set and payload.name is not None:
        duplicate = db.execute(
            select(Collection).where(
                Collection.user_id == user.id,
                Collection.id != collection_id,
                func.lower(Collection.name) == payload.name.lower(),
            )
        ).scalar_one_or_none()
        if duplicate is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"A collection named '{payload.name}' already exists.",
            )
        collection.name = payload.name

    if "description" in payload.model_fields_set:
        collection.description = payload.description

    db.commit()
    db.refresh(collection)

    doc_count = db.execute(
        select(func.count(Document.id)).where(
            Document.collection_id == collection.id,
            Document.user_id == user.id,
        )
    ).scalar_one()

    return _to_collection_response(collection, doc_count)


def delete_collection(
    db: Session,
    user: AuthenticatedUser,
    collection_id: UUID,
) -> UUID:
    """Delete a collection owned by the authenticated user."""
    collection = get_owned_collection(db, user, collection_id)

    # Clear collection_id on user's documents before deletion to guarantee consistent state
    docs = db.execute(
        select(Document).where(
            Document.collection_id == collection.id,
            Document.user_id == user.id,
        )
    ).scalars().all()
    for doc in docs:
        doc.collection_id = None

    db.delete(collection)
    db.commit()
    return collection_id
