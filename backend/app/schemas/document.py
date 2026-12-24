"""Pydantic schemas for document metadata management, uploads, and ingestion."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DocumentUpdate(BaseModel):
    """Payload to update document metadata."""

    title: str | None = Field(default=None, min_length=1, max_length=300)
    category: str | None = Field(default=None, max_length=100)
    collection_id: UUID | None = None

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Document title cannot be blank.")
        return cleaned

    @field_validator("category")
    @classmethod
    def normalize_category(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class DocumentResponse(BaseModel):
    """Serialized document metadata returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_id: UUID
    collection_id: UUID | None = None
    collection_name: str | None = None
    title: str
    original_filename: str | None = None
    file_type: str
    file_size_bytes: int | None = None
    category: str | None = None
    processing_status: str
    error_message: str | None = None
    total_pages: int | None = None
    chunk_count: int = 0
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    """Paginated list response for user documents."""

    items: list[DocumentResponse]
    total: int
    limit: int
    offset: int


class DocumentUploadItemResponse(BaseModel):
    """Result for a single uploaded and processed document."""

    id: UUID
    filename: str
    title: str
    file_type: str
    file_size_bytes: int
    processing_status: str
    total_pages: int | None = None
    chunk_count: int = 0
    error_message: str | None = None


class DocumentUploadResponse(BaseModel):
    """Batch or single document upload response."""

    items: list[DocumentUploadItemResponse]
    total_uploaded: int
    completed_count: int
    failed_count: int


class DeleteResponse(BaseModel):
    """Standard confirmation payload after resource deletion."""

    status: str = "deleted"
    id: UUID
