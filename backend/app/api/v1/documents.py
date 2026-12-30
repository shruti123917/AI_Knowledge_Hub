"""Document upload, retry, metadata, summarization, and comparison endpoints."""

from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status as http_status
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.session import get_db
from app.schemas.document import (
    DeleteResponse,
    DocumentListResponse,
    DocumentResponse,
    DocumentUpdate,
    DocumentUploadResponse,
)
from app.schemas.intelligence import (
    CompareRequest,
    ComparisonResponse,
    SummarizeMultiRequest,
    SummarizeSingleRequest,
    SummaryResponse,
)
from app.services import comparison_service, document_service, ingestion_service, quota_service, summarization_service
from app.services.llm_service import LLMServiceError
from app.utils.auth import AuthenticatedUser, get_current_user
from app.utils.rate_limit import limit_llm_requests, limit_upload_requests

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=http_status.HTTP_201_CREATED,
    summary="Upload and process one or more documents",
)
async def upload_documents(
    files: list[UploadFile] = File(...),
    collection_id: UUID | None = Form(default=None),
    category: str | None = Form(default=None),
    current_user: AuthenticatedUser = Depends(get_current_user),
    _rate_limit: None = Depends(limit_upload_requests),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DocumentUploadResponse:
    """Upload files to private Supabase Storage, extract text, chunk, and store embeddings."""
    max_bytes = settings.max_upload_size_bytes
    payloads: list[tuple[str | None, str | None, bytes]] = []
    for upload in files:
        content = await upload.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=http_status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=(
                    f"File '{upload.filename or 'upload'}' exceeds the maximum allowed size of "
                    f"{settings.MAX_UPLOAD_SIZE_MB} MB."
                ),
            )
        payloads.append((upload.filename, upload.content_type, content))

    return ingestion_service.ingest_uploaded_files(
        db=db,
        user=current_user,
        files_payload=payloads,
        settings=settings,
        collection_id=collection_id,
        category=category,
    )


@router.post(
    "/summarize",
    response_model=SummaryResponse,
    status_code=http_status.HTTP_201_CREATED,
    summary="Summarize one or more selected documents",
)
def summarize_multiple_documents(
    payload: SummarizeMultiRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    _rate_limit: None = Depends(limit_llm_requests),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> SummaryResponse:
    """Generate and persist a structured summary across one or more documents."""
    quota_service.consume_user_quota(db, current_user, "summary", settings)
    try:
        return summarization_service.summarize_documents(
            db=db,
            user=current_user,
            document_ids=payload.document_ids,
            summary_type=payload.summary_type,
            settings=settings,
        )
    except LLMServiceError:
        quota_service.refund_user_quota(db, current_user, "summary", settings)
        raise


@router.get("/summaries", response_model=list[SummaryResponse], summary="List saved summaries")
def list_summaries(
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[SummaryResponse]:
    """Return persisted document summaries owned by the authenticated user."""
    return summarization_service.list_summaries(db, current_user)


@router.delete(
    "/summaries/{summary_id}",
    response_model=DeleteResponse,
    summary="Delete saved summary",
)
def delete_summary(
    summary_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DeleteResponse:
    """Delete a persisted user-owned summary."""
    deleted_id = summarization_service.delete_summary(db, current_user, summary_id)
    return DeleteResponse(id=deleted_id)


@router.post(
    "/compare",
    response_model=ComparisonResponse,
    status_code=http_status.HTTP_201_CREATED,
    summary="Compare two documents",
)
def compare_documents(
    payload: CompareRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    _rate_limit: None = Depends(limit_llm_requests),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ComparisonResponse:
    """Compare two user-owned documents and persist the structured comparison report."""
    quota_service.consume_user_quota(db, current_user, "compare", settings)
    try:
        return comparison_service.compare_documents(
            db=db,
            user=current_user,
            document_ids=payload.document_ids,
            settings=settings,
            focus=payload.focus,
        )
    except LLMServiceError:
        quota_service.refund_user_quota(db, current_user, "compare", settings)
        raise


@router.get("/comparisons", response_model=list[ComparisonResponse], summary="List saved comparisons")
def list_comparisons(
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[ComparisonResponse]:
    """Return persisted document comparisons owned by the authenticated user."""
    return comparison_service.list_comparisons(db, current_user)


@router.delete(
    "/comparisons/{comparison_id}",
    response_model=DeleteResponse,
    summary="Delete saved comparison",
)
def delete_comparison(
    comparison_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DeleteResponse:
    """Delete a persisted user-owned comparison report."""
    deleted_id = comparison_service.delete_comparison(db, current_user, comparison_id)
    return DeleteResponse(id=deleted_id)


@router.post(
    "/{document_id}/summarize",
    response_model=SummaryResponse,
    status_code=http_status.HTTP_201_CREATED,
    summary="Summarize a single document",
)
def summarize_single_document(
    document_id: UUID,
    payload: SummarizeSingleRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    _rate_limit: None = Depends(limit_llm_requests),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> SummaryResponse:
    """Generate and persist a structured summary for a single user-owned document."""
    quota_service.consume_user_quota(db, current_user, "summary", settings)
    try:
        return summarization_service.summarize_documents(
            db=db,
            user=current_user,
            document_ids=[document_id],
            summary_type=payload.summary_type,
            settings=settings,
        )
    except LLMServiceError:
        quota_service.refund_user_quota(db, current_user, "summary", settings)
        raise


@router.post(
    "/{document_id}/retry",
    response_model=DocumentResponse,
    summary="Retry document processing",
)
def retry_document_processing(
    document_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DocumentResponse:
    """Safely reprocess a document using its preserved private storage original."""
    return ingestion_service.retry_document_processing(
        db=db,
        user=current_user,
        document_id=document_id,
        settings=settings,
    )


@router.get("", response_model=DocumentListResponse, summary="List user documents")
def list_documents(
    search: str | None = Query(default=None, max_length=200),
    category: str | None = Query(default=None, max_length=100),
    collection_id: UUID | None = Query(default=None),
    file_type: str | None = Query(default=None, max_length=50),
    status: str | None = Query(default=None, max_length=50),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentListResponse:
    """List documents owned by the authenticated user with optional metadata filters."""
    return document_service.list_documents(
        db=db,
        user=current_user,
        search=search,
        category=category,
        collection_id=collection_id,
        file_type=file_type,
        processing_status=status,
        limit=limit,
        offset=offset,
    )


@router.get("/{document_id}", response_model=DocumentResponse, summary="Get document details")
def get_document(
    document_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentResponse:
    """Return metadata details for a document owned by the authenticated user."""
    return document_service.get_document(db, current_user, document_id)


@router.patch("/{document_id}", response_model=DocumentResponse, summary="Update document metadata")
def update_document(
    document_id: UUID,
    payload: DocumentUpdate,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentResponse:
    """Update title, category, or collection assignment for a user-owned document."""
    return document_service.update_document(db, current_user, document_id, payload)


@router.delete("/{document_id}", response_model=DeleteResponse, summary="Delete document")
def delete_document(
    document_id: UUID,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DeleteResponse:
    """Delete a document record, its chunks, and its private storage file."""
    deleted_id = document_service.delete_document(
        db=db,
        user=current_user,
        document_id=document_id,
        settings=settings,
    )
    return DeleteResponse(id=deleted_id)
