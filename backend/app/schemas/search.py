"""Pydantic schemas for semantic, keyword, and hybrid document search."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator


class SearchRequest(BaseModel):
    """Query payload for semantic, keyword, or hybrid chunk retrieval."""

    query: str = Field(min_length=1, max_length=1000)
    mode: Literal["hybrid", "semantic", "keyword"] = "hybrid"
    top_k: int = Field(default=6, ge=1, le=20)
    scope_type: Literal["all", "document", "collection"] = "all"
    scope_id: UUID | None = None

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Search query cannot be blank.")
        return cleaned

    @model_validator(mode="after")
    def validate_scope(self) -> "SearchRequest":
        if self.scope_type in ("document", "collection") and self.scope_id is None:
            raise ValueError(f"scope_id is required when scope_type is '{self.scope_type}'.")
        if self.scope_type == "all":
            self.scope_id = None
        return self


class SearchResultItem(BaseModel):
    """Single retrieved document chunk with provenance and ranking scores."""

    chunk_id: UUID
    document_id: UUID
    document_title: str
    filename: str
    chunk_index: int
    page_number: int | None = None
    excerpt: str
    content: str
    semantic_score: float | None = None
    keyword_score: float | None = None
    hybrid_score: float = 0.0
    matched_by: list[str] = Field(default_factory=list)


class SearchResponse(BaseModel):
    """Search endpoint response payload."""

    query: str
    mode: Literal["hybrid", "semantic", "keyword"]
    total: int
    results: list[SearchResultItem] = Field(default_factory=list)
