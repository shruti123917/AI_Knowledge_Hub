"""Database operations for user-owned document metadata, chunk counts, and deletion."""

from uuid import UUID

from fastapi import HTTPException, status
import httpx
from sqlalchemy import delete, func, or_, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.database.session import apply_rls_context
from app.models.entities import Collection, Document, DocumentChunk
from app.schemas.dashboard import CategoryCount, DashboardSummaryResponse
from app.schemas.document import DocumentListResponse, DocumentResponse, DocumentUpdate
from app.services import storage_service
from app.services.collection_service import get_owned_collection
from app.utils.auth import AuthenticatedUser

RESEARCH_PAPER_CATEGORIES = {"research paper", "research papers", "research_paper", "paper"}
NOTE_CATEGORIES = {"study notes", "study note", "notes", "note", "study_notes"}


def _to_document_response(
    document: Document,
    collection_name: str | None = None,
    chunk_count: int = 0,
) -> DocumentResponse:
    return DocumentResponse(
        id=document.id,
        user_id=document.user_id,
        collection_id=document.collection_id,
        collection_name=collection_name,
        title=document.title,
        original_filename=document.original_filename,
        file_type=document.file_type,
        file_size_bytes=document.file_size_bytes,
        category=document.category,
        processing_status=document.processing_status,
        error_message=document.error_message,
        total_pages=document.total_pages,
        chunk_count=int(chunk_count),
        created_at=document.created_at,
        updated_at=document.updated_at,
    )


def get_owned_document_record(
    db: Session,
    user: AuthenticatedUser,
    document_id: UUID,
) -> Document:
    """Return the ORM Document entity if owned by `user`, else raise 404."""
    document = db.execute(
        select(Document).where(Document.id == document_id, Document.user_id == user.id)
    ).scalar_one_or_none()
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    return document


def list_documents(
    db: Session,
    user: AuthenticatedUser,
    search: str | None = None,
    category: str | None = None,
    collection_id: UUID | None = None,
    file_type: str | None = None,
    processing_status: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> DocumentListResponse:
    """List documents owned by the authenticated user with optional metadata filters."""
    apply_rls_context(db, user.id, user.email)

    conditions = [Document.user_id == user.id]

    if search and search.strip():
        pattern = f"%{search.strip()}%"
        conditions.append(
            or_(
                Document.title.ilike(pattern),
                Document.original_filename.ilike(pattern),
                Document.category.ilike(pattern),
            )
        )

    if category and category.strip():
        conditions.append(func.lower(Document.category) == category.strip().lower())

    if collection_id is not None:
        conditions.append(Document.collection_id == collection_id)

    if file_type and file_type.strip():
        conditions.append(func.lower(Document.file_type) == file_type.strip().lower())

    if processing_status and processing_status.strip():
        conditions.append(
            func.lower(Document.processing_status) == processing_status.strip().lower()
        )

    total = db.execute(select(func.count(Document.id)).where(*conditions)).scalar_one()

    chunk_counts_sq = (
        select(
            DocumentChunk.document_id.label("doc_id"),
            func.count(DocumentChunk.id).label("chunk_count"),
        )
        .where(DocumentChunk.user_id == user.id)
        .group_by(DocumentChunk.document_id)
        .subquery()
    )

    stmt = (
        select(
            Document,
            Collection.name,
            func.coalesce(chunk_counts_sq.c.chunk_count, 0),
        )
        .outerjoin(
            Collection,
            (Collection.id == Document.collection_id) & (Collection.user_id == user.id),
        )
        .outerjoin(chunk_counts_sq, chunk_counts_sq.c.doc_id == Document.id)
        .where(*conditions)
        .order_by(Document.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    rows = db.execute(stmt).all()

    return DocumentListResponse(
        items=[_to_document_response(doc, col_name, c_count) for doc, col_name, c_count in rows],
        total=int(total),
        limit=limit,
        offset=offset,
    )


def get_document(
    db: Session,
    user: AuthenticatedUser,
    document_id: UUID,
) -> DocumentResponse:
    """Fetch a single document ensuring ownership by the authenticated user."""
    apply_rls_context(db, user.id, user.email)

    row = db.execute(
        select(Document, Collection.name)
        .outerjoin(
            Collection,
            (Collection.id == Document.collection_id) & (Collection.user_id == user.id),
        )
        .where(Document.id == document_id, Document.user_id == user.id)
    ).one_or_none()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    doc, col_name = row
    chunk_count = int(
        db.execute(
            select(func.count(DocumentChunk.id)).where(
                DocumentChunk.document_id == doc.id,
                DocumentChunk.user_id == user.id,
            )
        ).scalar_one()
    )
    return _to_document_response(doc, col_name, chunk_count)


def update_document(
    db: Session,
    user: AuthenticatedUser,
    document_id: UUID,
    payload: DocumentUpdate,
) -> DocumentResponse:
    """Update metadata for a document owned by the authenticated user."""
    apply_rls_context(db, user.id, user.email)

    document = get_owned_document_record(db, user, document_id)

    if "title" in payload.model_fields_set and payload.title is not None:
        document.title = payload.title

    if "category" in payload.model_fields_set:
        document.category = payload.category

    if "collection_id" in payload.model_fields_set:
        if payload.collection_id is not None:
            get_owned_collection(db, user, payload.collection_id)
        document.collection_id = payload.collection_id

    db.commit()
    db.refresh(document)
    return get_document(db, user, document.id)


def delete_document(
    db: Session,
    user: AuthenticatedUser,
    document_id: UUID,
    settings: Settings | None = None,
    http_client: httpx.Client | None = None,
) -> UUID:
    """Delete a document, its chunks, and its private Supabase Storage file."""
    apply_rls_context(db, user.id, user.email)

    document = get_owned_document_record(db, user, document_id)
    storage_path = document.storage_path

    db.execute(
        delete(DocumentChunk).where(
            DocumentChunk.document_id == document.id,
            DocumentChunk.user_id == user.id,
        )
    )
    db.delete(document)
    db.commit()

    if storage_path and settings is not None and settings.SUPABASE_URL and settings.SUPABASE_SERVICE_ROLE_KEY:
        storage_service.delete_file(settings, storage_path, http_client=http_client)

    return document_id


def get_dashboard_summary(
    db: Session,
    user: AuthenticatedUser,
) -> DashboardSummaryResponse:
    """Compute real document, category, and collection counts for the authenticated user."""
    apply_rls_context(db, user.id, user.email)

    total_documents = int(
        db.execute(
            select(func.count(Document.id)).where(Document.user_id == user.id)
        ).scalar_one()
    )
    total_collections = int(
        db.execute(
            select(func.count(Collection.id)).where(Collection.user_id == user.id)
        ).scalar_one()
    )

    category_rows = db.execute(
        select(
            Document.category,
            func.count(Document.id).label("count"),
        )
        .where(Document.user_id == user.id)
        .group_by(Document.category)
        .order_by(func.count(Document.id).desc())
    ).all()

    research_papers_count = 0
    notes_count = 0
    merged_categories: dict[str, int] = {}
    for raw_cat_name, cat_count in category_rows:
        count_int = int(cat_count)
        cat_name = (raw_cat_name or "").strip() or "Uncategorized"
        merged_categories[cat_name] = merged_categories.get(cat_name, 0) + count_int
        normalized = cat_name.lower()
        if normalized in RESEARCH_PAPER_CATEGORIES:
            research_papers_count += count_int
        elif normalized in NOTE_CATEGORIES:
            notes_count += count_int

    distribution = [
        CategoryCount(category=name, count=count)
        for name, count in sorted(merged_categories.items(), key=lambda item: item[1], reverse=True)
    ]

    recent_rows = db.execute(
        select(Document, Collection.name)
        .outerjoin(
            Collection,
            (Collection.id == Document.collection_id) & (Collection.user_id == user.id),
        )
        .where(Document.user_id == user.id)
        .order_by(Document.created_at.desc())
        .limit(5)
    ).all()

    return DashboardSummaryResponse(
        total_documents=total_documents,
        total_collections=total_collections,
        research_papers_count=research_papers_count,
        notes_count=notes_count,
        category_distribution=distribution,
        recent_documents=[_to_document_response(doc, col_name) for doc, col_name in recent_rows],
    )
