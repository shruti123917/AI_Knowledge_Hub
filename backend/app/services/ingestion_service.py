"""End-to-end document ingestion, processing lifecycle, and retry orchestration."""

import logging
from uuid import UUID, uuid4

from fastapi import HTTPException, status
import httpx
from sqlalchemy import delete
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import Settings
from app.database.session import apply_rls_context
from app.models.entities import Document, DocumentChunk
from app.schemas.document import (
    DocumentResponse,
    DocumentUploadItemResponse,
    DocumentUploadResponse,
)
from app.services import document_service, storage_service
from app.services.chunking_service import chunk_sections
from app.services.collection_service import get_owned_collection
from app.services.embedding_service import EmbeddingServiceError, generate_embeddings
from app.services.extraction_service import DocumentExtractionError, extract_document
from app.utils.auth import AuthenticatedUser
from app.utils.file_validation import build_user_storage_path, validate_uploaded_file

logger = logging.getLogger(__name__)


def _replace_document_chunks(
    db: Session,
    document: Document,
    chunks,
    embeddings: list[list[float]],
) -> None:
    """Safely replace any existing chunks for `document` inside the current transaction."""
    db.execute(
        delete(DocumentChunk).where(
            DocumentChunk.document_id == document.id,
            DocumentChunk.user_id == document.user_id,
        )
    )
    db.flush()

    for chunk, vector in zip(chunks, embeddings, strict=True):
        db.add(
            DocumentChunk(
                document_id=document.id,
                user_id=document.user_id,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                content=chunk.content,
                embedding=vector,
            )
        )


def process_document_bytes(
    db: Session,
    document: Document,
    file_bytes: bytes,
    settings: Settings,
    embedding_model_override=None,
) -> int:
    """Extract text, chunk, embed, and persist chunks for an existing `Document` record.

    Updates `processing_status` through `processing` -> `completed` (or `failed`).
    Returns the number of persisted chunks on success, or 0 on failure.
    """
    document.processing_status = "processing"
    document.error_message = None
    db.commit()
    db.refresh(document)

    try:
        extraction = extract_document(file_bytes, document.file_type)
        chunks = chunk_sections(
            extraction.sections,
            target_tokens=settings.CHUNK_TARGET_TOKENS,
            overlap_tokens=settings.CHUNK_OVERLAP_TOKENS,
        )
        if not chunks:
            raise DocumentExtractionError(
                "No meaningful text chunks could be produced from this document."
            )

        embeddings = generate_embeddings(
            [chunk.content for chunk in chunks],
            settings=settings,
            model_override=embedding_model_override,
        )
        if len(embeddings) != len(chunks):
            raise EmbeddingServiceError("Mismatch between chunk count and embedding count.")

        _replace_document_chunks(db, document, chunks, embeddings)
        document.total_pages = extraction.total_pages
        document.processing_status = "completed"
        document.error_message = None
        db.commit()
        db.refresh(document)
        return len(chunks)

    except (DocumentExtractionError, EmbeddingServiceError) as exc:
        db.rollback()
        apply_rls_context(db, document.user_id)
        document.processing_status = "failed"
        document.error_message = str(exc)[:1000]
        db.commit()
        db.refresh(document)
        return 0
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Database error persisting chunks for document %s: %s", document.id, exc.__class__.__name__)
        apply_rls_context(db, document.user_id)
        document.processing_status = "failed"
        document.error_message = "Failed to persist document chunks in the database."
        db.commit()
        db.refresh(document)
        return 0
    except Exception as exc:
        db.rollback()
        logger.exception("Unexpected error processing document %s", document.id, exc_info=exc)
        apply_rls_context(db, document.user_id)
        document.processing_status = "failed"
        document.error_message = "Unexpected processing failure occurred."
        db.commit()
        db.refresh(document)
        return 0


def ingest_uploaded_files(
    db: Session,
    user: AuthenticatedUser,
    files_payload: list[tuple[str | None, str | None, bytes]],
    settings: Settings,
    collection_id: UUID | None = None,
    category: str | None = None,
    http_client: httpx.Client | None = None,
    embedding_model_override=None,
) -> DocumentUploadResponse:
    """Validate, store in private Supabase Storage, register in DB, and process files."""
    if not files_payload:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one file must be provided for upload.",
        )

    apply_rls_context(db, user.id, user.email)

    if collection_id is not None:
        get_owned_collection(db, user, collection_id)

    cleaned_category = category.strip() if category and category.strip() else None

    # Validate every file upfront so invalid extensions/sizes fail fast cleanly
    validated_files = [
        validate_uploaded_file(filename, content_type, content, settings)
        for filename, content_type, content in files_payload
    ]

    results: list[DocumentUploadItemResponse] = []
    completed_count = 0
    failed_count = 0

    for item in validated_files:
        doc_id = uuid4()
        storage_path = build_user_storage_path(user.id, doc_id, item.safe_filename)

        try:
            storage_service.upload_file_bytes(
                settings=settings,
                storage_path=storage_path,
                content=item.content,
                content_type=item.content_type,
                http_client=http_client,
            )
        except storage_service.StorageServiceError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

        document = Document(
            id=doc_id,
            user_id=user.id,
            collection_id=collection_id,
            title=item.title,
            original_filename=item.original_filename,
            file_type=item.file_type,
            file_size_bytes=item.file_size_bytes,
            category=cleaned_category,
            processing_status="uploaded",
            storage_path=storage_path,
        )
        try:
            db.add(document)
            db.commit()
            db.refresh(document)
        except Exception:
            db.rollback()
            storage_service.delete_file(settings, storage_path, http_client=http_client)
            raise

        chunk_count = process_document_bytes(
            db=db,
            document=document,
            file_bytes=item.content,
            settings=settings,
            embedding_model_override=embedding_model_override,
        )

        if document.processing_status == "completed":
            completed_count += 1
        else:
            failed_count += 1

        results.append(
            DocumentUploadItemResponse(
                id=document.id,
                filename=document.original_filename,
                title=document.title,
                file_type=document.file_type,
                file_size_bytes=document.file_size_bytes or item.file_size_bytes,
                processing_status=document.processing_status,
                total_pages=document.total_pages,
                chunk_count=chunk_count,
                error_message=document.error_message,
            )
        )

    return DocumentUploadResponse(
        items=results,
        total_uploaded=len(results),
        completed_count=completed_count,
        failed_count=failed_count,
    )


def retry_document_processing(
    db: Session,
    user: AuthenticatedUser,
    document_id: UUID,
    settings: Settings,
    http_client: httpx.Client | None = None,
    embedding_model_override=None,
) -> DocumentResponse:
    """Reprocess a failed or existing document using its preserved private Storage file."""
    apply_rls_context(db, user.id, user.email)

    document = document_service.get_owned_document_record(db, user, document_id)
    if not document.storage_path:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This document has no stored original file available to retry.",
        )

    try:
        file_bytes = storage_service.download_file_bytes(
            settings=settings,
            storage_path=document.storage_path,
            http_client=http_client,
        )
    except storage_service.StorageServiceError as exc:
        document.processing_status = "failed"
        document.error_message = str(exc)
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    process_document_bytes(
        db=db,
        document=document,
        file_bytes=file_bytes,
        settings=settings,
        embedding_model_override=embedding_model_override,
    )
    return document_service.get_document(db, user, document.id)
