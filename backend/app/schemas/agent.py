"""Pydantic schemas for the Phase 6 LangGraph Research Agent."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.schemas.chat import CitationItem

AgentScopeType = Literal["all", "document", "documents", "collection"]
AgentExecutionStatus = Literal["pending", "running", "completed", "insufficient_evidence", "failed"]
AgentRequestComplexity = Literal["simple", "moderate", "complex"]
AgentTurnMode = Literal["research", "followup", "synthesize_existing"]


class AgentResearchRequest(BaseModel):
    """Request payload to start a new autonomous research session."""

    query: str = Field(..., min_length=3, max_length=2000)
    scope_type: AgentScopeType = Field(default="all")
    scope_id: UUID | None = None
    document_ids: list[UUID] = Field(default_factory=list, max_length=12)
    max_iterations: int | None = Field(default=None, ge=1, le=5)


class AgentContinueRequest(BaseModel):
    """Request payload to continue an existing research session with a follow-up task."""

    query: str = Field(..., min_length=3, max_length=2000)
    document_ids: list[UUID] | None = Field(default=None, max_length=12)
    max_iterations: int | None = Field(default=None, ge=1, le=5)
    reuse_previous_evidence: bool = True
    report_only: bool = False


class AgentPlanStep(BaseModel):
    """Single actionable step in the agent's research plan."""

    step_number: int
    title: str
    description: str
    tool_hint: str = "hybrid_search"
    status: Literal["pending", "completed", "partial", "skipped"] = "pending"
    search_query: str = ""
    subquestion: str = ""
    target_document_id: str | None = None
    rationale: str = ""


class AgentEvidenceItem(BaseModel):
    """Normalized, user-owned evidence snippet collected during graph execution."""

    evidence_id: str
    source_number: int
    document_id: UUID
    filename: str
    document_title: str
    chunk_id: UUID
    chunk_index: int
    page_number: int | None = None
    excerpt: str
    content: str = ""
    step_number: int | None = None
    tool_used: str = "hybrid_search"
    relevance_note: str = ""
    score: float | None = None


class AgentToolCallRecord(BaseModel):
    """Audit record for a controlled tool invocation executed by the agent."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_count: int = 0
    status: Literal["success", "empty", "error", "blocked"] = "success"
    summary: str = ""
    duration_ms: int = 0
    step_number: int | None = None
    iteration: int = 1
    output_summary: str = ""


class AgentTimelineStep(BaseModel):
    """UI-ready execution stage status along the LangGraph workflow."""

    stage: str
    label: str
    status: Literal["pending", "active", "completed", "skipped", "failed"] = "pending"
    detail: str = ""


class AgentExecutionMetrics(BaseModel):
    """Observability metrics for one research agent run."""

    execution_id: str
    session_id: UUID
    nodes_executed: list[str] = Field(default_factory=list)
    tool_calls_count: int = 0
    retrieval_count: int = 0
    iteration_count: int = 0
    duration_ms: int = 0
    model_used: str = ""
    llm_errors: list[str] = Field(default_factory=list)
    status: AgentExecutionStatus = "completed"


class AgentComparativeRow(BaseModel):
    """Structured cross-document comparison row inside a research report."""

    dimension: str
    comparisons: dict[str, str] = Field(default_factory=dict)


class AgentFindingGroup(BaseModel):
    """Research finding categorized by corroboration or contradiction across sources."""

    finding: str
    agreement_type: Literal["corroborated", "single_source", "contradictory", "gap"] = "single_source"
    supporting_sources: list[int] = Field(default_factory=list)
    document_titles: list[str] = Field(default_factory=list)
    evidence_type: Literal["fact", "interpretation", "hypothesis"] = "fact"
    is_supported: bool = True
    validation_note: str = ""


class AgentFinalReport(BaseModel):
    """Validated final research report returned to the user."""

    executive_summary: str
    research_objective: str
    research_methodology: str
    document_types: list[str] = Field(default_factory=list)
    subquestions_addressed: list[str] = Field(default_factory=list)
    major_findings: list[AgentFindingGroup] = Field(default_factory=list)
    methods_and_details: list[str] = Field(default_factory=list)
    comparative_analysis: list[AgentComparativeRow] = Field(default_factory=list)
    supporting_evidence: list[str] = Field(default_factory=list)
    facts_and_observations: list[str] = Field(default_factory=list)
    interpretations: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    research_gaps: list[str] = Field(default_factory=list)
    research_opportunities: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    contradictions_and_limitations: list[str] = Field(default_factory=list)
    unavailable_information: list[str] = Field(default_factory=list)
    unsupported_claims_removed: list[str] = Field(default_factory=list)
    conclusion: str
    evidence_sufficient: bool = True
    validated_citations: list[CitationItem] = Field(default_factory=list)
    rejected_citations_count: int = 0
    coverage_note: str = ""
    evidence_inspected_count: int = 0
    evidence_total_count: int = 0
    omitted_evidence_count: int = 0


class AgentTurnRecord(BaseModel):
    """Complete record of one research turn inside a persistent session."""

    turn_index: int
    query: str
    research_objective: str = ""
    complexity: AgentRequestComplexity = "moderate"
    mode: AgentTurnMode = "research"
    subquestions: list[str] = Field(default_factory=list)
    requires_multi_step: bool = True
    plan: list[AgentPlanStep] = Field(default_factory=list)
    evidence: list[AgentEvidenceItem] = Field(default_factory=list)
    tool_calls: list[AgentToolCallRecord] = Field(default_factory=list)
    tool_notes: list[str] = Field(default_factory=list)
    evaluation_summary: dict[str, Any] = Field(default_factory=dict)
    timeline: list[AgentTimelineStep] = Field(default_factory=list)
    report: AgentFinalReport | None = None
    metrics: AgentExecutionMetrics
    error_message: str | None = None
    created_at: datetime


class AgentSessionSummary(BaseModel):
    """Compact summary item for the research session history list."""

    session_id: UUID
    title: str
    scope_type: AgentScopeType = "all"
    scope_id: UUID | None = None
    document_ids: list[UUID] = Field(default_factory=list)
    status: AgentExecutionStatus = "completed"
    turns_count: int = 0
    latest_query: str = ""
    created_at: datetime
    updated_at: datetime


class AgentSessionResponse(BaseModel):
    """Full research session including ordered turns, reports, evidence, and metrics."""

    session_id: UUID
    user_id: UUID
    title: str
    scope_type: AgentScopeType = "all"
    scope_id: UUID | None = None
    document_ids: list[UUID] = Field(default_factory=list)
    status: AgentExecutionStatus = "completed"
    turns: list[AgentTurnRecord] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class AgentSessionListResponse(BaseModel):
    """List of research sessions owned by the current user."""

    items: list[AgentSessionSummary]
    total: int


class AgentStatusResponse(BaseModel):
    """Live or persisted workflow status snapshot for a research session."""

    session_id: UUID
    status: AgentExecutionStatus
    current_stage: str | None = None
    iteration_count: int = 0
    nodes_executed: list[str] = Field(default_factory=list)
    timeline: list[AgentTimelineStep] = Field(default_factory=list)
    error_message: str | None = None
    updated_at: datetime
