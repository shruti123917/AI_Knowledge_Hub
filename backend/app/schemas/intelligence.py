"""Pydantic schemas for Phase 5: Summarizer, Comparison, Study Mode, and Research Intelligence."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from app.schemas.chat import CitationItem


# ---------------------------------------------------------------------------
# 1. AI Document Summarizer
# ---------------------------------------------------------------------------


class SummarizeSingleRequest(BaseModel):
    """Request to summarize a single document."""

    summary_type: Literal["short", "detailed", "section_wise"] = "detailed"


class SummarizeMultiRequest(BaseModel):
    """Request to summarize one or more selected documents."""

    document_ids: list[UUID] = Field(min_length=1, max_length=10)
    summary_type: Literal["short", "detailed", "section_wise"] = "detailed"


class SectionSummaryItem(BaseModel):
    section_title: str
    summary: str
    page_range: str = ""
    section_heading: str = ""
    source_numbers: list[int] = Field(default_factory=list)


class TerminologyItem(BaseModel):
    term: str
    definition: str


class SummaryLLMOutput(BaseModel):
    """Validated JSON structure expected from LLM for summarization."""

    document_type: str = "general"
    overview: str
    background: str = ""
    main_topics: list[str] = Field(default_factory=list)
    methodology_and_details: list[str] = Field(default_factory=list)
    section_summaries: list[SectionSummaryItem] = Field(default_factory=list)
    important_points: list[str] = Field(default_factory=list)
    key_terminology: list[TerminologyItem] = Field(default_factory=list)
    important_findings: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    key_takeaways: list[str] = Field(default_factory=list)
    conclusions: list[str] = Field(default_factory=list)
    cited_sources: list[int] = Field(default_factory=list)


class SummaryResponse(BaseModel):
    """Persisted structured document summary with source citations and honest coverage metadata."""

    id: UUID
    summary_type: Literal["short", "detailed", "section_wise"]
    document_ids: list[UUID]
    document_titles: list[str]
    document_types: list[str] = Field(default_factory=list)
    overview: str
    background: str = ""
    main_topics: list[str] = Field(default_factory=list)
    methodology_and_details: list[str] = Field(default_factory=list)
    section_summaries: list[SectionSummaryItem] = Field(default_factory=list)
    important_points: list[str] = Field(default_factory=list)
    key_terminology: list[TerminologyItem] = Field(default_factory=list)
    important_findings: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    key_takeaways: list[str] = Field(default_factory=list)
    conclusions: list[str] = Field(default_factory=list)
    citations: list[CitationItem] = Field(default_factory=list)
    coverage: "CoverageMetadata | None" = None
    rejected_citations_count: int = 0
    validation_warnings: list[str] = Field(default_factory=list)
    hierarchical_batches_used: int = 1
    model_used: str
    created_at: datetime


# ---------------------------------------------------------------------------
# Shared Evidence Coverage Metadata (Phase 11)
# ---------------------------------------------------------------------------


class DocumentCoverageItem(BaseModel):
    document_id: str
    title: str
    filename: str
    total_chunks: int = 0
    analyzed_chunks: int = 0
    coverage_pct: float = 0.0
    total_pages: int | None = None
    analyzed_pages: list[int] = Field(default_factory=list)
    omitted_pages: list[int] = Field(default_factory=list)
    is_partial: bool = False


class CoverageMetadata(BaseModel):
    total_chunks: int = 0
    analyzed_chunks: int = 0
    omitted_chunk_count: int = 0
    coverage_pct: float = 0.0
    analyzed_pages: list[int] = Field(default_factory=list)
    omitted_pages: list[int] = Field(default_factory=list)
    is_partial: bool = False
    per_document: list[DocumentCoverageItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 2. Document Comparison (Phase 11 Content-Grounded 2-Stage Engine)
# ---------------------------------------------------------------------------


class CompareRequest(BaseModel):
    """Request to compare two user-owned documents."""

    document_ids: list[UUID] = Field(min_length=2, max_length=2)
    focus: str | None = Field(default=None, max_length=300)

    @field_validator("document_ids")
    @classmethod
    def ensure_distinct_documents(cls, value: list[UUID]) -> list[UUID]:
        if len(set(value)) != 2:
            raise ValueError("Please select two distinct documents to compare.")
        return value


class DocumentEvidenceFieldLLM(BaseModel):
    dimension: str
    value: str
    source_numbers: list[int] = Field(default_factory=list)


class DocumentEvidenceProfileLLM(BaseModel):
    """Structured per-document evidence profile extracted prior to comparison."""

    document_type: str = "general"
    scope_summary: str = ""
    fields: list[DocumentEvidenceFieldLLM] = Field(default_factory=list)
    key_metrics_and_results: list[str] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    unique_topics: list[str] = Field(default_factory=list)
    cited_sources: list[int] = Field(default_factory=list)


class SideBySideDimension(BaseModel):
    dimension: str
    document_a: str
    document_b: str
    key_difference: str = ""
    source_numbers_a: list[int] = Field(default_factory=list)
    source_numbers_b: list[int] = Field(default_factory=list)


class ComparisonObservation(BaseModel):
    point: str
    details: str
    category: str = ""
    significance: str = ""
    source_numbers: list[int] = Field(default_factory=list)
    source_numbers_a: list[int] = Field(default_factory=list)
    source_numbers_b: list[int] = Field(default_factory=list)


class MissingInfoSummary(BaseModel):
    missing_in_first: list[str] = Field(default_factory=list)
    missing_in_second: list[str] = Field(default_factory=list)
    research_gaps: list[str] = Field(default_factory=list)


class StrengthsWeaknessesSummary(BaseModel):
    document_a_strengths: list[str] = Field(default_factory=list)
    document_a_weaknesses: list[str] = Field(default_factory=list)
    document_b_strengths: list[str] = Field(default_factory=list)
    document_b_weaknesses: list[str] = Field(default_factory=list)


class ComparisonLLMOutput(BaseModel):
    """Validated JSON structure expected from LLM for content-grounded document comparison."""

    overview: str
    side_by_side: list[SideBySideDimension] = Field(default_factory=list)
    similarities: list[ComparisonObservation] = Field(default_factory=list)
    differences: list[ComparisonObservation] = Field(default_factory=list)
    methodology_comparison: list[SideBySideDimension] = Field(default_factory=list)
    results_metrics_comparison: list[SideBySideDimension] = Field(default_factory=list)
    conflicting_information: list[ComparisonObservation] = Field(default_factory=list)
    missing_information: MissingInfoSummary = Field(default_factory=MissingInfoSummary)
    strengths_and_weaknesses: StrengthsWeaknessesSummary = Field(default_factory=StrengthsWeaknessesSummary)
    important_observations: list[str] = Field(default_factory=list)
    final_summary: str
    cited_sources: list[int] = Field(default_factory=list)


class ComparisonResponse(BaseModel):
    """Persisted structured comparison report across two documents."""

    id: UUID
    document_ids: list[UUID]
    document_titles: list[str]
    document_types: list[str] = Field(default_factory=list)
    focus: str | None = None
    overview: str
    side_by_side: list[SideBySideDimension] = Field(default_factory=list)
    similarities: list[ComparisonObservation] = Field(default_factory=list)
    differences: list[ComparisonObservation] = Field(default_factory=list)
    methodology_comparison: list[SideBySideDimension] = Field(default_factory=list)
    results_metrics_comparison: list[SideBySideDimension] = Field(default_factory=list)
    conflicting_information: list[ComparisonObservation] = Field(default_factory=list)
    missing_information: MissingInfoSummary = Field(default_factory=MissingInfoSummary)
    strengths_and_weaknesses: StrengthsWeaknessesSummary = Field(default_factory=StrengthsWeaknessesSummary)
    important_observations: list[str] = Field(default_factory=list)
    final_summary: str
    citations: list[CitationItem] = Field(default_factory=list)
    coverage: CoverageMetadata | None = None
    rejected_citations_count: int = 0
    validation_warnings: list[str] = Field(default_factory=list)
    model_used: str
    created_at: datetime


# ---------------------------------------------------------------------------
# 3. AI Study Mode
# ---------------------------------------------------------------------------


class StudyGenerateRequest(BaseModel):
    """Request to generate MCQs, flashcards, important questions, or practice quizzes."""

    document_ids: list[UUID] = Field(min_length=1, max_length=5)
    material_type: Literal["mcq", "flashcard", "important_questions", "quiz"] = "mcq"
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    count: int = Field(default=5, ge=1, le=15)


class MCQLLMItem(BaseModel):
    question: str
    options: list[str] = Field(min_length=4, max_length=4)
    correct_index: int = Field(ge=0, le=3)
    explanation: str
    cognitive_level: str = "conceptual"
    topic: str = ""
    source_number: int = 1


class MCQListLLMOutput(BaseModel):
    questions: list[MCQLLMItem] = Field(min_length=1)


class FlashcardLLMItem(BaseModel):
    front: str
    back: str
    topic: str = "Core Concept"
    cognitive_level: str = "recall"
    source_number: int = 1


class FlashcardListLLMOutput(BaseModel):
    flashcards: list[FlashcardLLMItem] = Field(min_length=1)


class ImportantQuestionLLMItem(BaseModel):
    question_type: Literal["short_answer", "long_answer"] = "short_answer"
    question: str
    suggested_answer: str
    cognitive_level: str = "analytical"
    topic: str = ""
    source_number: int = 1


class ImportantQuestionListLLMOutput(BaseModel):
    questions: list[ImportantQuestionLLMItem] = Field(min_length=1)


class MCQItem(BaseModel):
    id: str
    question: str
    options: list[str]
    correct_index: int
    correct_answer: str
    explanation: str
    cognitive_level: str = "conceptual"
    topic: str = ""
    source_number: int | None = None
    is_source_verified: bool = True
    document_id: UUID | None = None
    source_document: str | None = None
    page_number: int | None = None
    excerpt: str | None = None


class FlashcardItem(BaseModel):
    id: str
    front: str
    back: str
    topic: str
    cognitive_level: str = "recall"
    source_number: int | None = None
    is_source_verified: bool = True
    status: Literal["unseen", "known", "needs_revision"] = "unseen"
    document_id: UUID | None = None
    source_document: str | None = None
    page_number: int | None = None
    excerpt: str | None = None


class ImportantQuestionItem(BaseModel):
    id: str
    question_type: Literal["short_answer", "long_answer"]
    question: str
    suggested_answer: str
    cognitive_level: str = "analytical"
    topic: str = ""
    source_number: int | None = None
    is_source_verified: bool = True
    document_id: UUID | None = None
    source_document: str | None = None
    page_number: int | None = None
    excerpt: str | None = None


class StudyMaterialResponse(BaseModel):
    """Persisted study material payload returned by Study Mode endpoints."""

    id: UUID
    material_type: Literal["mcq", "flashcard", "important_questions", "quiz"]
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    document_ids: list[UUID]
    document_titles: list[str]
    document_types: list[str] = Field(default_factory=list)
    mcqs: list[MCQItem] = Field(default_factory=list)
    flashcards: list[FlashcardItem] = Field(default_factory=list)
    important_questions: list[ImportantQuestionItem] = Field(default_factory=list)
    last_score: dict | None = None
    coverage: CoverageMetadata | None = None
    rejected_citations_count: int = 0
    duplicates_removed_count: int = 0
    validation_warnings: list[str] = Field(default_factory=list)
    model_used: str
    created_at: datetime


class StudyGradeRequest(BaseModel):
    """Answers submitted by the learner for a persisted MCQ/Quiz session."""

    material_id: UUID
    answers: dict[str, int] = Field(default_factory=dict)


class GradedQuestionResult(BaseModel):
    question_id: str
    question: str
    selected_index: int | None = None
    correct_index: int
    correct_answer: str
    is_correct: bool
    explanation: str
    source_document: str | None = None
    page_number: int | None = None


class StudyGradeResponse(BaseModel):
    """Score calculation and per-question feedback for Practice Mode."""

    material_id: UUID
    total_questions: int
    correct_count: int
    score_percentage: float
    performance_summary: str
    results: list[GradedQuestionResult] = Field(default_factory=list)


class FlashcardProgressRequest(BaseModel):
    """Persist learner mastery flags for flashcards."""

    statuses: dict[str, Literal["unseen", "known", "needs_revision"]]


# ---------------------------------------------------------------------------
# 4. Research Intelligence
# ---------------------------------------------------------------------------


class ResearchAnalyzeRequest(BaseModel):
    """Request to run structured research intelligence across 1+ documents."""

    document_ids: list[UUID] = Field(min_length=1, max_length=10)
    focus: str | None = Field(default=None, max_length=300)


def _coerce_source_number(value: object) -> int | None:
    """Coerce numeric strings or `[Source N]` tokens to int; return None on null/invalid (never defaults to 1)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned.lower().startswith("[source"):
            cleaned = cleaned.strip("[]").split()[-1]
        if cleaned.isdigit():
            return int(cleaned)
    return None


def _coerce_source_number_list(value: object) -> list[int]:
    if value is None:
        return []
    if not isinstance(value, list):
        single = _coerce_source_number(value)
        return [single] if single is not None else []
    out: list[int] = []
    for item in value:
        coerced = _coerce_source_number(item)
        if coerced is not None:
            out.append(coerced)
    return out


class ResearchFindingLLMItem(BaseModel):
    finding: str
    evidence_type: str = "direct_finding"
    confidence: str = ""
    source_number: int | None = None

    @field_validator("source_number", mode="before")
    @classmethod
    def coerce_source_num(cls, value: object) -> int | None:
        return _coerce_source_number(value)


class ConceptRelationshipItem(BaseModel):
    source_concept: str
    relationship: str
    target_concept: str
    evidence: str
    source_numbers: list[int] = Field(default_factory=list)

    @field_validator("source_numbers", mode="before")
    @classmethod
    def coerce_rel_sources(cls, value: object) -> list[int]:
        return _coerce_source_number_list(value)


class ResearchContradictionLLMItem(BaseModel):
    point: str
    details: str
    source_numbers: list[int] = Field(default_factory=list)

    @field_validator("source_numbers", mode="before")
    @classmethod
    def coerce_contra_sources(cls, value: object) -> list[int]:
        return _coerce_source_number_list(value)


class ResearchContradictionItem(BaseModel):
    point: str
    details: str
    source_numbers: list[int] = Field(default_factory=list)
    document_titles: list[str] = Field(default_factory=list)
    is_verified: bool = True


class ResearchNamedEntities(BaseModel):
    authors: list[str] = Field(default_factory=list)
    models_or_algorithms: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    organizations_or_tools: list[str] = Field(default_factory=list)

    @field_validator("authors", "models_or_algorithms", "datasets", "organizations_or_tools", mode="before")
    @classmethod
    def coerce_entity_list(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            cleaned = value.strip()
            return [cleaned] if cleaned and cleaned.lower() not in ("none", "n/a", "not mentioned", "not reported") else []
        if isinstance(value, list):
            return [str(item).strip() for item in value if item is not None and str(item).strip()]
        return []


class ResearchLLMOutput(BaseModel):
    """Validated JSON structure expected from LLM for Research Intelligence."""

    document_type: str = "general"
    executive_overview: str
    key_findings: list[ResearchFindingLLMItem] = Field(default_factory=list)
    inferences: list[ResearchFindingLLMItem] = Field(default_factory=list)
    important_concepts: list[str] = Field(default_factory=list)
    named_entities: ResearchNamedEntities = Field(default_factory=ResearchNamedEntities)
    main_arguments: list[str] = Field(default_factory=list)
    methodologies: list[str] = Field(default_factory=list)
    results_and_conclusions: list[str] = Field(default_factory=list)
    contradictions: list[ResearchContradictionLLMItem] = Field(default_factory=list)
    supported_research_gaps: list[str] = Field(default_factory=list)
    unanswered_questions: list[str] = Field(default_factory=list)
    research_opportunities: list[str] = Field(default_factory=list)
    concept_relationships: list[ConceptRelationshipItem] = Field(default_factory=list)
    common_themes: list[str] = Field(default_factory=list)
    cited_sources: list[int] = Field(default_factory=list)


class ResearchFindingItem(BaseModel):
    finding: str
    evidence_type: str = "direct_finding"
    confidence: str = ""
    source_number: int | None = None
    is_source_verified: bool = True
    document_id: UUID | None = None
    filename: str | None = None
    document_title: str | None = None
    page_number: int | None = None
    excerpt: str | None = None


class ResearchReportResponse(BaseModel):
    """Persisted structured research intelligence report with grounded citations and honest coverage."""

    id: UUID
    document_ids: list[UUID]
    document_titles: list[str]
    document_types: list[str] = Field(default_factory=list)
    executive_overview: str
    key_findings: list[ResearchFindingItem] = Field(default_factory=list)
    inferences: list[ResearchFindingItem] = Field(default_factory=list)
    important_concepts: list[str] = Field(default_factory=list)
    named_entities: ResearchNamedEntities = Field(default_factory=ResearchNamedEntities)
    main_arguments: list[str] = Field(default_factory=list)
    methodologies: list[str] = Field(default_factory=list)
    results_and_conclusions: list[str] = Field(default_factory=list)
    contradictions: list[ResearchContradictionItem] = Field(default_factory=list)
    supported_research_gaps: list[str] = Field(default_factory=list)
    unanswered_questions: list[str] = Field(default_factory=list)
    research_opportunities: list[str] = Field(default_factory=list)
    concept_relationships: list[ConceptRelationshipItem] = Field(default_factory=list)
    common_themes: list[str] = Field(default_factory=list)
    citations: list[CitationItem] = Field(default_factory=list)
    coverage: CoverageMetadata | None = None
    rejected_citations_count: int = 0
    validation_warnings: list[str] = Field(default_factory=list)
    model_used: str
    created_at: datetime
