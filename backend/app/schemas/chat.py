"""Pydantic schemas for RAG chat sessions, messages, and verifiable citations."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class CitationItem(BaseModel):
    """Verifiable source citation grounded strictly in a retrieved database chunk."""

    source_number: int
    document_id: UUID
    filename: str
    document_title: str
    chunk_id: UUID
    chunk_index: int
    page_number: int | None = None
    excerpt: str
    similarity_score: float | None = None
    keyword_score: float | None = None
    hybrid_score: float = 0.0
    matched_by: list[str] = Field(default_factory=list)


class ChatSessionCreate(BaseModel):
    """Payload to create a new chat session."""

    title: str | None = Field(default=None, max_length=200)
    scope_type: Literal["all", "document", "collection"] = "all"
    scope_id: UUID | None = None

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def validate_scope(self) -> "ChatSessionCreate":
        if self.scope_type in ("document", "collection") and self.scope_id is None:
            raise ValueError(f"scope_id is required when scope_type is '{self.scope_type}'.")
        if self.scope_type == "all":
            self.scope_id = None
        return self


class ChatSessionResponse(BaseModel):
    """Serialized chat session metadata."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_id: UUID
    title: str
    scope_type: str
    scope_id: UUID | None = None
    created_at: datetime
    updated_at: datetime


class ChatSessionListResponse(BaseModel):
    """List of user-owned chat sessions."""

    items: list[ChatSessionResponse]
    total: int


class ChatMessageResponse(BaseModel):
    """Serialized chat message with optional source citations."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    session_id: UUID
    role: Literal["user", "assistant"]
    content: str
    citations: list[CitationItem] = Field(default_factory=list)
    created_at: datetime


class ChatSessionDetailResponse(BaseModel):
    """Chat session metadata alongside ordered conversation messages."""

    session: ChatSessionResponse
    messages: list[ChatMessageResponse] = Field(default_factory=list)


class ChatAskRequest(BaseModel):
    """Question request sent to the RAG chat endpoint."""

    question: str = Field(min_length=1, max_length=2000)
    session_id: UUID | None = None
    scope_type: Literal["all", "document", "collection"] = "all"
    scope_id: UUID | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question cannot be blank.")
        return cleaned

    @model_validator(mode="after")
    def validate_scope(self) -> "ChatAskRequest":
        if self.scope_type in ("document", "collection") and self.scope_id is None:
            raise ValueError(f"scope_id is required when scope_type is '{self.scope_type}'.")
        if self.scope_type == "all":
            self.scope_id = None
        return self


class ChatAskResponse(BaseModel):
    """RAG assistant response with grounded citations, intent metadata, and retrieval metrics."""

    session_id: UUID
    session_title: str
    user_message_id: UUID
    assistant_message_id: UUID
    answer: str
    citations: list[CitationItem] = Field(default_factory=list)
    no_relevant_documents: bool = False
    query_intent: str = "factual"
    rejected_citations_count: int = 0
    coverage_note: str | None = None
    model_used: str | None = None
    retrieval_counts: dict[str, int] = Field(default_factory=dict)
