"""Pydantic schemas for dashboard summary metrics."""

from pydantic import BaseModel, Field

from app.schemas.document import DocumentResponse


class CategoryCount(BaseModel):
    """Document count grouped by category."""

    category: str
    count: int


class DashboardSummaryResponse(BaseModel):
    """Aggregated counts and recent documents for the authenticated user."""

    total_documents: int
    total_collections: int
    research_papers_count: int
    notes_count: int
    category_distribution: list[CategoryCount] = Field(default_factory=list)
    recent_documents: list[DocumentResponse] = Field(default_factory=list)
