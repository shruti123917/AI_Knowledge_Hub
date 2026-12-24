"""LangGraph typed state definitions and safe additive reducers for the Research Agent."""

import operator
from typing import Annotated, Any
from typing_extensions import TypedDict


def _merge_unique_strings(existing: list[str] | None, incoming: list[str] | None) -> list[str]:
    """Append unseen non-empty strings while preserving order."""
    merged = list(existing or [])
    seen = {item.strip().lower() for item in merged if item}
    for item in incoming or []:
        cleaned = (item or "").strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            merged.append(cleaned)
    return merged


def _merge_unique_evidence(
    existing: list[dict[str, Any]] | None,
    incoming: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Accumulate evidence items without overwriting prior chunks or adding duplicate chunk_ids."""
    merged = [dict(item) for item in (existing or [])]
    index_by_chunk: dict[str, int] = {}
    for idx, item in enumerate(merged):
        cid = str(item.get("chunk_id") or item.get("evidence_id") or "")
        if cid:
            index_by_chunk[cid] = idx

    for item in incoming or []:
        cid = str(item.get("chunk_id") or item.get("evidence_id") or "")
        if not cid:
            continue
        if cid in index_by_chunk:
            prev = merged[index_by_chunk[cid]]
            prev_score = float(prev.get("score") or 0.0)
            new_score = float(item.get("score") or 0.0)
            if new_score > prev_score:
                prev["score"] = item.get("score")
            if not prev.get("relevance_note") and item.get("relevance_note"):
                prev["relevance_note"] = item["relevance_note"]
        else:
            index_by_chunk[cid] = len(merged)
            merged.append(dict(item))

    for source_num, item in enumerate(merged, start=1):
        item["source_number"] = source_num
    return merged


class ResearchAgentState(TypedDict, total=False):
    """Typed LangGraph state shared across planning, retrieval, evaluation, and synthesis nodes."""

    # Session & Scope
    user_id: str
    research_query: str
    session_id: str
    execution_id: str
    scope_type: str
    scope_id: str | None
    document_ids: list[str]
    available_documents: list[dict[str, Any]]
    prior_context: list[dict[str, Any]]
    prior_evidence: list[dict[str, Any]]
    reuse_previous_evidence: bool
    report_only: bool

    # Query Understanding & Planning
    research_objective: str
    complexity: str
    followup_intent: str
    subquestions: list[str]
    key_concepts: list[str]
    expected_output: str
    requires_multi_step: bool
    research_plan: list[dict[str, Any]]
    current_research_step: int

    # Iterative Retrieval & Evidence Collection
    search_queries: Annotated[list[str], _merge_unique_strings]
    pending_queries: list[dict[str, Any]]
    executed_tool_signatures: Annotated[list[str], _merge_unique_strings]
    retrieved_chunks: Annotated[list[dict[str, Any]], _merge_unique_evidence]
    evidence_collection: list[dict[str, Any]]
    tool_calls: Annotated[list[dict[str, Any]], operator.add]
    tool_notes: Annotated[list[str], _merge_unique_strings]
    retrieval_count: int
    no_new_evidence_streak: int
    tool_budget_exhausted: bool

    # Evaluation & Loop Control
    relevance_evaluation: dict[str, Any]
    missing_information: list[str]
    iteration_count: int
    max_iterations: int

    # Synthesis, Citations & Observability
    final_report: dict[str, Any] | None
    citations: list[dict[str, Any]]
    rejected_citations_count: int
    nodes_executed: Annotated[list[str], operator.add]
    execution_status: str
    error_information: Annotated[list[str], operator.add]
    model_used: str
