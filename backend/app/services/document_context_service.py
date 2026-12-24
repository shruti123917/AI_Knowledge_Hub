"""Shared helpers for loading user-owned document chunks, content-aware evidence selection, coverage tracking, and citation validation."""

from dataclasses import dataclass
import math
import re
from typing import Literal
from uuid import UUID

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings
from app.database.session import apply_rls_context
from app.models.entities import Document, DocumentChunk, StudyMaterial
from app.schemas.chat import CitationItem
from app.services.retrieval_service import COMPLETED_STATUSES, RetrievedChunk, make_excerpt
from app.utils.auth import AuthenticatedUser

DocumentType = Literal["research_paper", "technical_doc", "general"]

_MARKDOWN_HEADING_RE = re.compile(r"^\s{0,3}#{1,4}\s+([A-Za-z0-9][^\n]{2,90})$")
_NUMBERED_HEADING_RE = re.compile(r"^\s*\d+(?:\.\d+){0,3}\.?\s+([A-Z][A-Za-z0-9\-:&,/() ]{2,80})\s*$")
_METRIC_CUE_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*(?:%|ms|sec|seconds|minutes|gb|mb|kb|tokens?/s|x\b|fold)\b"
    r"|\b(?:recall|precision|f1|accuracy|auc|bleu|rouge|mrr|ndcg|latency|throughput|rmse|mae|p\s*[<>=]\s*0?\.\d+)\b"
    r"|\btable\s+\d+\b|\bfigure\s+\d+\b|\bfig\.\s*\d+\b)",
    re.IGNORECASE,
)
_TABLE_LINE_RE = re.compile(r"(?:\|[^|\n]+\|[^|\n]+\|)|(?:^\s*\S+(?:\s{2,}\d+(?:\.\d+)?%?){2,}\s*$)", re.MULTILINE)

_RESEARCH_PAPER_CUES = (
    "abstract", "methodology", "experimental setup", "experiment", "dataset",
    "evaluation metrics", "ablation", "baseline", "hypothesis", "literature review",
    "related work", "future work", "limitations", "findings", "p-value",
    "statistically significant", "benchmarks", "recall@", "f1 score", "accuracy",
    "proposed method", "proposed model", "we propose", "et al.", "references",
)
_TECHNICAL_DOC_CUES = (
    "architecture", "endpoint", "api", "configuration", "deployment", "docker",
    "kubernetes", "database", "schema", "postgres", "authentication", "authorization",
    "security", "installation", "dependency", "dependencies", "sdk", "cli",
    "component", "components", "middleware", "pipeline", "webhook", "migration",
    "scalability", "latency", "environment variable", "implementation", "troubleshooting",
)
_HIGH_VALUE_SECTION_CUES = (
    "abstract", "introduction", "background", "problem", "objective", "overview",
    "method", "methodology", "algorithm", "architecture", "design", "implementation",
    "component", "dataset", "experiment", "evaluation", "metric", "result",
    "finding", "comparison", "discussion", "limitation", "threat", "security",
    "contradiction", "gap", "future work", "conclusion", "recommendation", "takeaway",
)
_LOW_VALUE_SECTION_CUES = (
    "references", "bibliography", "acknowledgment", "acknowledgement",
    "table of contents", "copyright", "appendix index",
)


@dataclass
class SourceReference:
    """Verifiable chunk reference mapped to a numbered `[Source N]` index."""

    source_number: int
    document_id: UUID
    filename: str
    document_title: str
    chunk_id: UUID
    chunk_index: int
    page_number: int | None
    excerpt: str


def load_owned_processed_documents(
    db: Session,
    user: AuthenticatedUser,
    document_ids: list[UUID],
) -> list[Document]:
    """Fetch user-owned documents preserving requested order and ensuring they are processed."""
    apply_rls_context(db, user.id, user.email)

    unique_ids: list[UUID] = []
    seen = set()
    for doc_id in document_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            unique_ids.append(doc_id)

    if not unique_ids:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one document must be selected.",
        )

    rows = db.execute(
        select(Document).where(
            Document.id.in_(unique_ids),
            Document.user_id == user.id,
        )
    ).scalars().all()

    by_id = {doc.id: doc for doc in rows}
    ordered_docs: list[Document] = []
    for doc_id in unique_ids:
        doc = by_id.get(doc_id)
        if doc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="One or more selected documents were not found.",
            )
        if doc.processing_status not in COMPLETED_STATUSES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Document '{doc.title}' is not processed yet "
                    f"(current status: {doc.processing_status})."
                ),
            )
        ordered_docs.append(doc)

    return ordered_docs


def load_ordered_chunks_for_documents(
    db: Session,
    user: AuthenticatedUser,
    documents: list[Document],
) -> list[RetrievedChunk]:
    """Load all non-empty chunks for `documents` in document & chunk order."""
    doc_by_id = {doc.id: doc for doc in documents}
    doc_order = {doc.id: idx for idx, doc in enumerate(documents)}

    rows = db.execute(
        select(DocumentChunk)
        .where(
            DocumentChunk.document_id.in_(list(doc_by_id.keys())),
            DocumentChunk.user_id == user.id,
        )
        .order_by(DocumentChunk.chunk_index.asc())
    ).scalars().all()

    chunks: list[RetrievedChunk] = []
    for row in rows:
        if not row.content or not row.content.strip():
            continue
        doc = doc_by_id[row.document_id]
        chunks.append(
            RetrievedChunk(
                chunk_id=row.id,
                document_id=doc.id,
                document_title=doc.title,
                filename=doc.original_filename,
                chunk_index=row.chunk_index,
                page_number=row.page_number,
                content=row.content.strip(),
                matched_by=["document"],
            )
        )

    chunks.sort(key=lambda c: (doc_order[c.document_id], c.chunk_index))
    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Selected document(s) contain no extracted text chunks.",
        )
    return chunks


def detect_document_type(
    chunks: list[RetrievedChunk],
    title: str = "",
    filename: str = "",
) -> DocumentType:
    """Heuristically classify document type without LLM calls or schema changes."""
    sample_text = " ".join(
        [title or "", filename or ""] + [c.content[:1200] for c in chunks[:10]]
    ).lower()
    if not sample_text.strip():
        return "general"

    # Cap per-cue frequency at 2 so one repeated word (e.g. "pipeline") cannot drown out distinct domain cues
    research_score = sum(min(sample_text.count(cue), 2) for cue in _RESEARCH_PAPER_CUES)
    tech_score = sum(min(sample_text.count(cue), 2) for cue in _TECHNICAL_DOC_CUES)

    if research_score >= 4 and research_score >= tech_score:
        return "research_paper"
    if tech_score >= 4 and tech_score > research_score:
        return "technical_doc"
    if research_score >= 2 and research_score > tech_score:
        return "research_paper"
    if tech_score >= 2 and tech_score > research_score:
        return "technical_doc"
    return "general"


def detect_section_markers(chunks: list[RetrievedChunk]) -> list[dict[str, object]]:
    """Detect probable section headings from chunk text (no `section_heading` DB column needed)."""
    markers: list[dict[str, object]] = []
    seen: set[tuple[int, str]] = set()
    for chunk in chunks:
        for raw_line in (chunk.content or "").splitlines()[:10]:
            line = raw_line.strip()
            if not line or len(line) > 95:
                continue
            heading: str | None = None
            m = _MARKDOWN_HEADING_RE.match(line)
            if m:
                heading = m.group(1).strip()
            else:
                m2 = _NUMBERED_HEADING_RE.match(line)
                if m2:
                    heading = line.strip()
                elif line.isupper() and 4 <= len(line) <= 60 and any(ch.isalpha() for ch in line):
                    heading = line.title()
                else:
                    lowered = line.rstrip(":").lower()
                    if len(line) <= 45 and any(lowered == cue or lowered.startswith(cue + " ") for cue in _HIGH_VALUE_SECTION_CUES):
                        heading = line.rstrip(":")
            if heading:
                key = (chunk.chunk_index, heading.lower())
                if key not in seen:
                    seen.add(key)
                    markers.append(
                        {
                            "chunk_index": chunk.chunk_index,
                            "page_number": chunk.page_number,
                            "heading": heading,
                        }
                    )
                    break
    return markers


def score_chunk_signal(chunk: RetrievedChunk) -> float:
    """Score chunk information density (metrics, tables, methodology, results, limitations, conclusions)."""
    text_body = chunk.content or ""
    if not text_body.strip():
        return 0.0
    lowered = text_body.lower()
    score = 0.0

    # Penalize boilerplate / references / TOC chunks gently
    first_lines = " ".join(lowered.splitlines()[:3])
    if any(cue in first_lines for cue in _LOW_VALUE_SECTION_CUES):
        score -= 2.0

    # Quantitative metrics, benchmarks, percentages, Table/Figure references
    metric_hits = len(_METRIC_CUE_RE.findall(text_body))
    score += min(metric_hits * 0.8, 5.0)

    # Tabular / structured numerical data
    table_hits = len(_TABLE_LINE_RE.findall(text_body))
    score += min(table_hits * 1.2, 3.6)

    # High-value section headings / domain cues
    for line in text_body.splitlines()[:6]:
        l_strip = line.strip().lower()
        if len(l_strip) <= 80 and any(cue in l_strip for cue in _HIGH_VALUE_SECTION_CUES):
            score += 1.5
            break

    # Substantive length bonus (avoid tiny fragments or headers)
    word_count = len(text_body.split())
    if word_count >= 120:
        score += 1.0
    elif word_count < 30:
        score -= 1.0

    # Presence of explicit analytical/contrast language
    for kw in ("however", "limitation", "trade-off", "tradeoff", "compared to", "outperforms", "contrary", "conclusion", "we find", "key finding"):
        if kw in lowered:
            score += 0.4

    return round(score, 3)


def build_coverage_metadata(
    all_chunks: list[RetrievedChunk],
    selected_chunks: list[RetrievedChunk],
    documents: list[Document] | None = None,
) -> dict[str, object]:
    """Compute honest coverage metadata exposing analyzed vs omitted chunks and pages."""
    selected_ids = {c.chunk_id for c in selected_chunks}
    all_by_doc: dict[UUID, list[RetrievedChunk]] = {}
    for c in all_chunks:
        all_by_doc.setdefault(c.document_id, []).append(c)

    doc_lookup = {d.id: d for d in (documents or [])}
    per_doc: list[dict[str, object]] = []
    all_analyzed_pages: set[tuple[UUID, int]] = set()
    all_total_pages: set[tuple[UUID, int]] = set()

    for doc_id, doc_chunks in all_by_doc.items():
        doc_selected = [c for c in doc_chunks if c.chunk_id in selected_ids]
        total_c = len(doc_chunks)
        analyzed_c = len(doc_selected)
        pct = round((analyzed_c / total_c) * 100.0, 1) if total_c else 0.0
        doc_pages = sorted({c.page_number for c in doc_chunks if c.page_number is not None})
        analyzed_pages = sorted({c.page_number for c in doc_selected if c.page_number is not None})
        omitted_pages = sorted(set(doc_pages) - set(analyzed_pages))
        for p in doc_pages:
            all_total_pages.add((doc_id, p))
        for p in analyzed_pages:
            all_analyzed_pages.add((doc_id, p))

        doc_obj = doc_lookup.get(doc_id)
        per_doc.append(
            {
                "document_id": str(doc_id),
                "title": doc_obj.title if doc_obj else doc_chunks[0].document_title,
                "filename": doc_obj.original_filename if doc_obj else doc_chunks[0].filename,
                "total_chunks": total_c,
                "analyzed_chunks": analyzed_c,
                "coverage_pct": pct,
                "total_pages": (doc_obj.total_pages if doc_obj and doc_obj.total_pages else (len(doc_pages) or None)),
                "analyzed_pages": analyzed_pages,
                "omitted_pages": omitted_pages,
                "is_partial": analyzed_c < total_c,
            }
        )

    total_all = len(all_chunks)
    analyzed_all = len([c for c in all_chunks if c.chunk_id in selected_ids])
    overall_pct = round((analyzed_all / total_all) * 100.0, 1) if total_all else 0.0
    combined_omitted_pages = sorted({p for _, p in (all_total_pages - all_analyzed_pages)})
    combined_analyzed_pages = sorted({p for _, p in all_analyzed_pages})

    return {
        "total_chunks": total_all,
        "analyzed_chunks": analyzed_all,
        "omitted_chunk_count": max(0, total_all - analyzed_all),
        "coverage_pct": overall_pct,
        "analyzed_pages": combined_analyzed_pages,
        "omitted_pages": combined_omitted_pages,
        "is_partial": analyzed_all < total_all,
        "per_document": per_doc,
    }


def select_balanced_chunks(
    db: Session,
    user: AuthenticatedUser,
    doc: Document,
    query: str | None = None,
    max_chars: int = 12000,
    settings: Settings | None = None,
    all_chunks: list[RetrievedChunk] | None = None,
    max_focused: int = 6,
) -> tuple[list[RetrievedChunk], dict[str, object]]:
    """Select content-aware chunks balancing focus relevance, high-signal sections, and full-doc positional spread."""
    from app.services import retrieval_service  # local import avoids circular dependency

    ordered = list(all_chunks) if all_chunks is not None else load_ordered_chunks_for_documents(db, user, [doc])
    total_chars = sum(len(c.content) + 120 for c in ordered)
    if total_chars <= max_chars:
        return ordered, build_coverage_metadata(ordered, ordered, [doc])

    selected: list[RetrievedChunk] = []
    seen_ids: set[UUID] = set()
    used_chars = 0

    def _try_add(chunk: RetrievedChunk) -> bool:
        nonlocal used_chars
        if chunk.chunk_id in seen_ids:
            return False
        cost = len(chunk.content) + 120
        if selected and used_chars + cost > max_chars:
            return False
        seen_ids.add(chunk.chunk_id)
        selected.append(chunk)
        used_chars += cost
        return True

    # 1. Focused hybrid retrieval when a specific focus/query is provided
    if query and query.strip() and settings is not None:
        focused_hits, _ = retrieval_service.hybrid_search(
            db=db,
            user=user,
            query=query.strip(),
            settings=settings,
            top_k=max_focused,
            scope_type="document",
            scope_id=doc.id,
        )
        for hit in focused_hits:
            _try_add(hit)

    # 2. Opening & closing anchor chunks (abstract/intro + conclusion/summary)
    if ordered:
        _try_add(ordered[0])
        if len(ordered) > 1:
            _try_add(ordered[-1])

    # 3. Ensure globally high-signal chunks (metrics, tables, results, methodology, limitations)
    #    aren't crowded out when two key sections land in the same half of a document.
    interior = [c for c in ordered[1:-1] if c.chunk_id not in seen_ids]
    if interior:
        avg_cost = max(600, sum(len(c.content) + 120 for c in interior) // len(interior))
        est_remaining_slots = max(1, (max_chars - used_chars) // avg_cost)
        high_signal_cap = max(1, int(math.ceil(est_remaining_slots * 0.6)))
        scored_interior = [(score_chunk_signal(c), c) for c in interior]
        top_signal = [
            c for sc, c in sorted(scored_interior, key=lambda pair: pair[0], reverse=True) if sc >= 2.0
        ][:high_signal_cap]
        for chunk in top_signal:
            _try_add(chunk)

    # 4. Positional buckets across the remaining interior so beginning, middle, and late sections stay covered.
    #    Inside each bucket, prefer the highest-signal chunk.
    interior = [c for c in ordered[1:-1] if c.chunk_id not in seen_ids]
    if interior and used_chars < max_chars * 0.95:
        avg_cost = max(600, sum(len(c.content) + 120 for c in interior) // len(interior))
        est_remaining_slots = max(1, (max_chars - used_chars) // avg_cost)
        num_buckets = max(1, min(len(interior), est_remaining_slots))
        bucket_size = len(interior) / float(num_buckets)

        bucket_winners: list[RetrievedChunk] = []
        bucket_runners_up: list[RetrievedChunk] = []
        for b_idx in range(num_buckets):
            start = int(math.floor(b_idx * bucket_size))
            end = int(math.floor((b_idx + 1) * bucket_size))
            bucket = interior[start : max(start + 1, end)]
            ranked = sorted(bucket, key=score_chunk_signal, reverse=True)
            bucket_winners.append(ranked[0])
            bucket_runners_up.extend(ranked[1:])

        for chunk in bucket_winners:
            _try_add(chunk)

        # 5. Fill any leftover budget with the highest-signal remaining chunks globally
        bucket_runners_up.sort(key=score_chunk_signal, reverse=True)
        for chunk in bucket_runners_up:
            if not _try_add(chunk) and used_chars >= max_chars * 0.92:
                break

    selected.sort(key=lambda c: c.chunk_index)
    coverage = build_coverage_metadata(ordered, selected, [doc])
    return selected, coverage


def partition_chunk_batches(
    chunks: list[RetrievedChunk],
    max_chars_per_batch: int = 11000,
    max_batches: int = 6,
) -> list[list[RetrievedChunk]]:
    """Group chunks into character-bounded batches, sampling evenly if an ultra-long book exceeds `max_batches`."""
    batches, _ = partition_chunk_batches_with_coverage(
        chunks=chunks,
        documents=None,
        max_chars_per_batch=max_chars_per_batch,
        max_batches=max_batches,
    )
    return batches


def partition_chunk_batches_with_coverage(
    chunks: list[RetrievedChunk],
    documents: list[Document] | None = None,
    max_chars_per_batch: int = 11000,
    max_batches: int = 6,
) -> tuple[list[list[RetrievedChunk]], dict[str, object]]:
    """Partition chunks into bounded batches and return honest coverage metadata if any interior batches were omitted."""
    if not chunks:
        return [], build_coverage_metadata([], [], documents)

    batches: list[list[RetrievedChunk]] = []
    current_batch: list[RetrievedChunk] = []
    current_chars = 0

    for chunk in chunks:
        chunk_len = len(chunk.content) + 120
        if current_batch and current_chars + chunk_len > max_chars_per_batch:
            batches.append(current_batch)
            current_batch = [chunk]
            current_chars = chunk_len
        else:
            current_batch.append(chunk)
            current_chars += chunk_len

    if current_batch:
        batches.append(current_batch)

    if len(batches) <= max_batches:
        selected_batches = batches
    else:
        # Evenly sample across the full document span so intro, middle, and conclusion are preserved
        step = (len(batches) - 1) / float(max_batches - 1) if max_batches > 1 else 1.0
        indices = sorted({round(i * step) for i in range(max_batches)})
        selected_batches = [batches[idx] for idx in indices]

    included_chunks = [c for batch in selected_batches for c in batch]
    coverage = build_coverage_metadata(chunks, included_chunks, documents)
    return selected_batches, coverage


def build_budgeted_sources_block(
    chunks: list[RetrievedChunk],
    start_index: int = 1,
    max_chars: int | None = None,
    compact: bool = False,
) -> tuple[str, dict[int, SourceReference], list[RetrievedChunk]]:
    """Format chunks into `<document_excerpts>` respecting `max_chars` and returning actually included chunks."""
    if max_chars is None:
        text_block, source_map = format_sources_block(chunks, start_index=start_index, compact=compact)
        return text_block, source_map, list(chunks)

    included: list[RetrievedChunk] = []
    used = 0
    for chunk in chunks:
        overhead = 35 if compact else 110
        cost = len(chunk.content) + overhead
        if included and used + cost > max_chars:
            break
        included.append(chunk)
        used += cost

    text_block, source_map = format_sources_block(included, start_index=start_index, compact=compact)
    return text_block, source_map, included


def validate_citations_strict(
    source_numbers: list[int],
    source_map: dict[int, SourceReference],
    allowed_document_ids: set[UUID] | None = None,
) -> tuple[list[CitationItem], list[int]]:
    """Validate `[Source N]` citations strictly with optional per-document ownership enforcement.

    Never fabricates replacements or falls back to arbitrary sources.
    Returns `(valid_citations, rejected_source_numbers)`.
    """
    seen: set[int] = set()
    valid: list[CitationItem] = []
    rejected: list[int] = []

    for raw in source_numbers:
        if not isinstance(raw, int):
            continue
        if raw in seen:
            continue
        seen.add(raw)
        ref = source_map.get(raw)
        if ref is None:
            rejected.append(raw)
            continue
        if allowed_document_ids is not None and ref.document_id not in allowed_document_ids:
            rejected.append(raw)
            continue
        valid.append(
            CitationItem(
                source_number=ref.source_number,
                document_id=ref.document_id,
                filename=ref.filename,
                document_title=ref.document_title,
                chunk_id=ref.chunk_id,
                chunk_index=ref.chunk_index,
                page_number=ref.page_number,
                excerpt=ref.excerpt,
                matched_by=["document"],
            )
        )

    return valid, rejected


def estimate_tokens(text: str) -> int:
    """Fast conservative token estimate (~3.6 chars/token for mixed technical prose + JSON)."""
    cleaned = text or ""
    if not cleaned:
        return 0
    return max(1, int(len(cleaned) / 3.6))


def sample_representative_chunks(
    chunks: list[RetrievedChunk],
    max_chars: int = 12000,
) -> list[RetrievedChunk]:
    """Select evenly spaced chunks covering intro, middle, and conclusion within `max_chars`."""
    if not chunks:
        return []
    total_chars = sum(len(c.content) + 40 for c in chunks)
    if total_chars <= max_chars:
        return list(chunks)

    # Always preserve opening and closing chunks, then sample evenly across the interior
    selected_indices: set[int] = {0}
    used = len(chunks[0].content) + 40
    if len(chunks) > 1 and used + len(chunks[-1].content) + 40 <= max_chars:
        selected_indices.add(len(chunks) - 1)
        used += len(chunks[-1].content) + 40

    if len(chunks) > 2:
        remaining = list(range(1, len(chunks) - 1))
        # Walk evenly by picking midpoint splits first (good spread across document)
        step = max(1, len(remaining) // max(1, (max_chars // 1800)))
        ordered_candidates = remaining[::step] + [i for i in remaining if i not in set(remaining[::step])]
        for idx in ordered_candidates:
            cost = len(chunks[idx].content) + 40
            if used + cost <= max_chars:
                selected_indices.add(idx)
                used += cost

    return [chunks[idx] for idx in sorted(selected_indices)]


def format_sources_block(
    chunks: list[RetrievedChunk],
    start_index: int = 1,
    compact: bool = False,
) -> tuple[str, dict[int, SourceReference]]:
    """Format chunks into `<document_excerpts>` with `[Source N]` provenance map."""
    blocks: list[str] = []
    source_map: dict[int, SourceReference] = {}

    for offset, chunk in enumerate(chunks):
        source_num = start_index + offset
        page_label = f"P{chunk.page_number}" if (compact and chunk.page_number is not None) else (
            f"Page {chunk.page_number}" if chunk.page_number is not None else "Page N/A"
        )
        if compact:
            header = f"[Source {source_num}] {page_label}"
        else:
            header = (
                f"[Source {source_num}] Document: {chunk.document_title} ({chunk.filename}) | "
                f"{page_label} | Chunk #{chunk.chunk_index}"
            )
        blocks.append(f"{header}\n{chunk.content}")
        source_map[source_num] = SourceReference(
            source_number=source_num,
            document_id=chunk.document_id,
            filename=chunk.filename,
            document_title=chunk.document_title,
            chunk_id=chunk.chunk_id,
            chunk_index=chunk.chunk_index,
            page_number=chunk.page_number,
            excerpt=make_excerpt(chunk.content, max_chars=280),
        )

    return "<document_excerpts>\n" + "\n\n---\n\n".join(blocks) + "\n</document_excerpts>", source_map


def resolve_citations(
    source_numbers: list[int],
    source_map: dict[int, SourceReference],
    fallback_limit: int = 0,
    allow_fallback: bool = False,
) -> list[CitationItem]:
    """Convert `[Source N]` numbers into verifiable `CitationItem` objects without inventing metadata.

    By default (`allow_fallback=False`), invalid or missing source numbers are dropped rather than
    silently replaced with arbitrary document chunks.
    """
    valid, _ = validate_citations_strict(source_numbers, source_map)
    if valid or not allow_fallback or fallback_limit <= 0:
        return valid

    fallback_citations: list[CitationItem] = []
    for num in sorted(source_map.keys())[:fallback_limit]:
        ref = source_map[num]
        fallback_citations.append(
            CitationItem(
                source_number=ref.source_number,
                document_id=ref.document_id,
                filename=ref.filename,
                document_title=ref.document_title,
                chunk_id=ref.chunk_id,
                chunk_index=ref.chunk_index,
                page_number=ref.page_number,
                excerpt=ref.excerpt,
                matched_by=["document"],
            )
        )
    return fallback_citations


def save_study_material(
    db: Session,
    user: AuthenticatedUser,
    material_type: str,
    payload: dict,
    document_id: UUID | None = None,
    difficulty: str | None = None,
) -> StudyMaterial:
    """Persist generated output in `study_materials` scoped to `user.id`."""
    apply_rls_context(db, user.id, user.email)
    record = StudyMaterial(
        user_id=user.id,
        document_id=document_id,
        material_type=material_type,
        difficulty=difficulty,
        payload=payload,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def list_study_materials(
    db: Session,
    user: AuthenticatedUser,
    material_types: tuple[str, ...],
    limit: int = 20,
) -> list[StudyMaterial]:
    """List persisted user-owned artifacts filtered by `material_type`."""
    apply_rls_context(db, user.id, user.email)
    return list(
        db.execute(
            select(StudyMaterial)
            .where(
                StudyMaterial.user_id == user.id,
                StudyMaterial.material_type.in_(material_types),
            )
            .order_by(StudyMaterial.created_at.desc())
            .limit(limit)
        ).scalars().all()
    )


def get_owned_study_material(
    db: Session,
    user: AuthenticatedUser,
    material_id: UUID,
) -> StudyMaterial:
    """Fetch a `StudyMaterial` row verifying ownership by `user`."""
    apply_rls_context(db, user.id, user.email)
    record = db.execute(
        select(StudyMaterial).where(
            StudyMaterial.id == material_id,
            StudyMaterial.user_id == user.id,
        )
    ).scalar_one_or_none()
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Generated resource not found.",
        )
    return record


def delete_study_material(
    db: Session,
    user: AuthenticatedUser,
    material_id: UUID,
) -> UUID:
    """Delete a user-owned `StudyMaterial` row."""
    record = get_owned_study_material(db, user, material_id)
    db.delete(record)
    db.commit()
    return material_id
