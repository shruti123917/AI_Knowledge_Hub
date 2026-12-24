"""Semantic vector search (pgvector), PostgreSQL full-text keyword search, and RRF hybrid ranking."""

from dataclasses import dataclass, field
import math
import re
from uuid import UUID

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.config import Settings
from app.database.session import apply_rls_context
from app.models.entities import Document, DocumentChunk
from app.services.collection_service import get_owned_collection
from app.services.document_service import get_owned_document_record
from app.services.embedding_service import generate_query_embedding
from app.utils.auth import AuthenticatedUser

COMPLETED_STATUSES = ("completed", "processed")
_KEYWORD_TOKEN_RE = re.compile(r"[A-Za-z0-9]{2,}")
_STOP_WORDS = {
    "about", "after", "all", "also", "and", "are", "because", "been", "between",
    "both", "but", "can", "could", "did", "does", "for", "from", "had", "has",
    "have", "how", "into", "its", "many", "more", "most", "not", "now", "only",
    "other", "our", "out", "over", "same", "should", "some", "such", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "through", "under", "very", "was", "were", "what", "when", "where",
    "which", "while", "who", "why", "will", "with", "would", "your",
}


@dataclass
class RetrievedChunk:
    """Retrieved document chunk with source metadata and ranking scores."""

    chunk_id: UUID
    document_id: UUID
    document_title: str
    filename: str
    chunk_index: int
    page_number: int | None
    content: str
    semantic_score: float | None = None
    keyword_score: float | None = None
    hybrid_score: float = 0.0
    matched_by: list[str] = field(default_factory=list)


def make_excerpt(content: str, max_chars: int = 280) -> str:
    """Return a clean, readable excerpt without breaking mid-word when possible."""
    collapsed = " ".join((content or "").split())
    if len(collapsed) <= max_chars:
        return collapsed
    cutoff = collapsed.rfind(" ", 0, max_chars - 3)
    if cutoff < max_chars // 2:
        cutoff = max_chars - 3
    return collapsed[:cutoff].rstrip() + "..."


def verify_search_scope(
    db: Session,
    user: AuthenticatedUser,
    scope_type: str = "all",
    scope_id: UUID | None = None,
) -> None:
    """Ensure the requested document or collection scope exists and belongs to `user`."""
    if scope_type == "document" and scope_id is not None:
        get_owned_document_record(db, user, scope_id)
    elif scope_type == "collection" and scope_id is not None:
        get_owned_collection(db, user, scope_id)


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _format_pgvector(vector: list[float]) -> str:
    return "[" + ",".join(f"{float(v):.8f}" for v in vector) + "]"


def _build_or_tsquery_string(query: str) -> str:
    """Build a safe PostgreSQL OR tsquery string from alphanumeric terms."""
    tokens = []
    seen = set()
    for raw in _KEYWORD_TOKEN_RE.findall(query.lower()):
        if raw in _STOP_WORDS or raw in seen:
            continue
        seen.add(raw)
        tokens.append(raw)
    return " | ".join(tokens[:12])


def semantic_search(
    db: Session,
    user: AuthenticatedUser,
    query: str,
    settings: Settings,
    limit: int | None = None,
    scope_type: str = "all",
    scope_id: UUID | None = None,
    model_override=None,
) -> list[RetrievedChunk]:
    """Search user-owned chunks using pgvector cosine similarity."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return []

    apply_rls_context(db, user.id, user.email)
    verify_search_scope(db, user, scope_type, scope_id)

    top_limit = limit or settings.RETRIEVAL_CANDIDATE_LIMIT
    min_score = settings.RETRIEVAL_MIN_SEMANTIC_SCORE
    query_vector = generate_query_embedding(
        cleaned_query,
        settings=settings,
        model_override=model_override,
    )

    bind = db.get_bind()
    is_postgres = bind is not None and bind.dialect.name == "postgresql"

    if is_postgres:
        vec_literal = _format_pgvector(query_vector)
        scope_clauses = ""
        params: dict[str, object] = {
            "user_id": user.id,
            "query_vec": vec_literal,
            "limit": top_limit,
        }
        if scope_type == "document" and scope_id is not None:
            scope_clauses = " AND d.id = :scope_id"
            params["scope_id"] = scope_id
        elif scope_type == "collection" and scope_id is not None:
            scope_clauses = " AND d.collection_id = :scope_id"
            params["scope_id"] = scope_id

        sql = text(
            f"""
            SELECT
                dc.id AS chunk_id,
                dc.document_id,
                d.title AS document_title,
                d.original_filename AS filename,
                dc.chunk_index,
                dc.page_number,
                dc.content,
                (1.0 - (dc.embedding <=> CAST(:query_vec AS vector({settings.EMBEDDING_DIMENSION})))) AS similarity
            FROM public.document_chunks dc
            JOIN public.documents d
              ON d.id = dc.document_id
             AND d.user_id = dc.user_id
            WHERE dc.user_id = :user_id
              AND d.user_id = :user_id
              AND dc.embedding IS NOT NULL
              AND d.processing_status IN ('completed', 'processed')
              {scope_clauses}
            ORDER BY dc.embedding <=> CAST(:query_vec AS vector({settings.EMBEDDING_DIMENSION})) ASC
            LIMIT :limit
            """
        )
        rows = db.execute(sql, params).all()
        results: list[RetrievedChunk] = []
        for row in rows:
            score = float(row.similarity) if row.similarity is not None else 0.0
            if score < min_score:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=row.chunk_id,
                    document_id=row.document_id,
                    document_title=row.document_title,
                    filename=row.filename,
                    chunk_index=int(row.chunk_index),
                    page_number=row.page_number,
                    content=row.content,
                    semantic_score=round(score, 4),
                    matched_by=["semantic"],
                )
            )
        return results

    # Dialect fallback (used in SQLite unit tests)
    stmt = (
        select(DocumentChunk, Document)
        .join(
            Document,
            (Document.id == DocumentChunk.document_id) & (Document.user_id == user.id),
        )
        .where(
            DocumentChunk.user_id == user.id,
            DocumentChunk.embedding.is_not(None),
            Document.processing_status.in_(COMPLETED_STATUSES),
        )
    )
    if scope_type == "document" and scope_id is not None:
        stmt = stmt.where(Document.id == scope_id)
    elif scope_type == "collection" and scope_id is not None:
        stmt = stmt.where(Document.collection_id == scope_id)

    scored: list[RetrievedChunk] = []
    for chunk, doc in db.execute(stmt).all():
        if not chunk.embedding:
            continue
        score = _cosine_similarity(query_vector, chunk.embedding)
        if score < min_score:
            continue
        scored.append(
            RetrievedChunk(
                chunk_id=chunk.id,
                document_id=doc.id,
                document_title=doc.title,
                filename=doc.original_filename,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                content=chunk.content,
                semantic_score=round(score, 4),
                matched_by=["semantic"],
            )
        )
    scored.sort(key=lambda item: item.semantic_score or 0.0, reverse=True)
    return scored[:top_limit]


def keyword_search(
    db: Session,
    user: AuthenticatedUser,
    query: str,
    settings: Settings,
    limit: int | None = None,
    scope_type: str = "all",
    scope_id: UUID | None = None,
) -> list[RetrievedChunk]:
    """Search user-owned chunks using PostgreSQL full-text search on `search_tsv`."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return []

    apply_rls_context(db, user.id, user.email)
    verify_search_scope(db, user, scope_type, scope_id)

    top_limit = limit or settings.RETRIEVAL_CANDIDATE_LIMIT
    bind = db.get_bind()
    is_postgres = bind is not None and bind.dialect.name == "postgresql"

    if is_postgres:
        scope_clauses = ""
        base_params: dict[str, object] = {
            "user_id": user.id,
            "query_text": cleaned_query,
            "limit": top_limit,
        }
        if scope_type == "document" and scope_id is not None:
            scope_clauses = " AND d.id = :scope_id"
            base_params["scope_id"] = scope_id
        elif scope_type == "collection" and scope_id is not None:
            scope_clauses = " AND d.collection_id = :scope_id"
            base_params["scope_id"] = scope_id

        websearch_sql = text(
            f"""
            WITH q AS (
                SELECT websearch_to_tsquery('english', :query_text) AS tsq
            )
            SELECT
                dc.id AS chunk_id,
                dc.document_id,
                d.title AS document_title,
                d.original_filename AS filename,
                dc.chunk_index,
                dc.page_number,
                dc.content,
                ts_rank_cd(dc.search_tsv, q.tsq) AS rank
            FROM public.document_chunks dc
            JOIN public.documents d
              ON d.id = dc.document_id
             AND d.user_id = dc.user_id
            CROSS JOIN q
            WHERE dc.user_id = :user_id
              AND d.user_id = :user_id
              AND d.processing_status IN ('completed', 'processed')
              AND dc.search_tsv @@ q.tsq
              {scope_clauses}
            ORDER BY rank DESC, dc.chunk_index ASC
            LIMIT :limit
            """
        )
        rows = db.execute(websearch_sql, base_params).all()

        # Natural-language questions often include extra terms not all present in one chunk;
        # fall back to OR-combined keywords on `search_tsv` when strict AND returns no hits.
        if not rows:
            or_expr = _build_or_tsquery_string(cleaned_query)
            if or_expr:
                or_params = {**base_params, "or_expr": or_expr}
                or_sql = text(
                    f"""
                    WITH q AS (
                        SELECT to_tsquery('english', :or_expr) AS tsq
                    )
                    SELECT
                        dc.id AS chunk_id,
                        dc.document_id,
                        d.title AS document_title,
                        d.original_filename AS filename,
                        dc.chunk_index,
                        dc.page_number,
                        dc.content,
                        ts_rank_cd(dc.search_tsv, q.tsq) AS rank
                    FROM public.document_chunks dc
                    JOIN public.documents d
                      ON d.id = dc.document_id
                     AND d.user_id = dc.user_id
                    CROSS JOIN q
                    WHERE dc.user_id = :user_id
                      AND d.user_id = :user_id
                      AND d.processing_status IN ('completed', 'processed')
                      AND dc.search_tsv @@ q.tsq
                      {scope_clauses}
                    ORDER BY rank DESC, dc.chunk_index ASC
                    LIMIT :limit
                    """
                )
                rows = db.execute(or_sql, or_params).all()

        return [
            RetrievedChunk(
                chunk_id=row.chunk_id,
                document_id=row.document_id,
                document_title=row.document_title,
                filename=row.filename,
                chunk_index=int(row.chunk_index),
                page_number=row.page_number,
                content=row.content,
                keyword_score=round(float(row.rank), 4),
                matched_by=["keyword"],
            )
            for row in rows
        ]

    # Dialect fallback (used in SQLite unit tests)
    tokens = [
        tok
        for tok in _KEYWORD_TOKEN_RE.findall(cleaned_query.lower())
        if tok not in _STOP_WORDS
    ]
    if not tokens:
        tokens = _KEYWORD_TOKEN_RE.findall(cleaned_query.lower())
    if not tokens:
        return []

    stmt = (
        select(DocumentChunk, Document)
        .join(
            Document,
            (Document.id == DocumentChunk.document_id) & (Document.user_id == user.id),
        )
        .where(
            DocumentChunk.user_id == user.id,
            Document.processing_status.in_(COMPLETED_STATUSES),
        )
    )
    if scope_type == "document" and scope_id is not None:
        stmt = stmt.where(Document.id == scope_id)
    elif scope_type == "collection" and scope_id is not None:
        stmt = stmt.where(Document.collection_id == scope_id)

    matches: list[RetrievedChunk] = []
    for chunk, doc in db.execute(stmt).all():
        lowered = chunk.content.lower()
        distinct_hits = sum(1 for tok in set(tokens) if tok in lowered)
        if distinct_hits == 0:
            continue
        freq_hits = sum(lowered.count(tok) for tok in set(tokens))
        score = (distinct_hits / len(set(tokens))) + (0.05 * min(freq_hits, 20))
        matches.append(
            RetrievedChunk(
                chunk_id=chunk.id,
                document_id=doc.id,
                document_title=doc.title,
                filename=doc.original_filename,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                content=chunk.content,
                keyword_score=round(score, 4),
                matched_by=["keyword"],
            )
        )
    matches.sort(key=lambda item: item.keyword_score or 0.0, reverse=True)
    return matches[:top_limit]


def merge_hybrid_results(
    semantic_hits: list[RetrievedChunk],
    keyword_hits: list[RetrievedChunk],
    top_k: int = 6,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Combine semantic and keyword rankings via Reciprocal Rank Fusion (RRF), deduplicating chunks."""
    merged: dict[UUID, RetrievedChunk] = {}

    for rank_idx, item in enumerate(semantic_hits):
        rrf_score = 1.0 / (rrf_k + rank_idx + 1)
        merged[item.chunk_id] = RetrievedChunk(
            chunk_id=item.chunk_id,
            document_id=item.document_id,
            document_title=item.document_title,
            filename=item.filename,
            chunk_index=item.chunk_index,
            page_number=item.page_number,
            content=item.content,
            semantic_score=item.semantic_score,
            keyword_score=None,
            hybrid_score=rrf_score,
            matched_by=["semantic"],
        )

    for rank_idx, item in enumerate(keyword_hits):
        rrf_score = 1.0 / (rrf_k + rank_idx + 1)
        existing = merged.get(item.chunk_id)
        if existing is not None:
            existing.keyword_score = item.keyword_score
            existing.hybrid_score += rrf_score
            if "keyword" not in existing.matched_by:
                existing.matched_by.append("keyword")
        else:
            merged[item.chunk_id] = RetrievedChunk(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                document_title=item.document_title,
                filename=item.filename,
                chunk_index=item.chunk_index,
                page_number=item.page_number,
                content=item.content,
                semantic_score=None,
                keyword_score=item.keyword_score,
                hybrid_score=rrf_score,
                matched_by=["keyword"],
            )

    ranked = list(merged.values())
    for item in ranked:
        item.hybrid_score = round(item.hybrid_score, 6)

    ranked.sort(
        key=lambda item: (item.hybrid_score, item.semantic_score or 0.0, item.keyword_score or 0.0),
        reverse=True,
    )
    return ranked[:top_k]


def hybrid_search_diverse(
    db: Session,
    user: AuthenticatedUser,
    query: str,
    settings: Settings,
    top_k: int | None = None,
    scope_type: str = "all",
    scope_id: UUID | None = None,
    max_per_document: int | None = None,
    model_override=None,
) -> tuple[list[RetrievedChunk], dict[str, int]]:
    """Hybrid search with multi-document round-robin diversity so one long doc doesn't crowd out others."""
    resolved_top_k = top_k or settings.RETRIEVAL_TOP_K
    candidate_limit = max(settings.RETRIEVAL_CANDIDATE_LIMIT, resolved_top_k * 3)

    semantic_hits = semantic_search(
        db=db,
        user=user,
        query=query,
        settings=settings,
        limit=candidate_limit,
        scope_type=scope_type,
        scope_id=scope_id,
        model_override=model_override,
    )
    keyword_hits = keyword_search(
        db=db,
        user=user,
        query=query,
        settings=settings,
        limit=candidate_limit,
        scope_type=scope_type,
        scope_id=scope_id,
    )
    ranked = merge_hybrid_results(
        semantic_hits=semantic_hits,
        keyword_hits=keyword_hits,
        top_k=max(candidate_limit, resolved_top_k * 2),
        rrf_k=settings.RETRIEVAL_RRF_K,
    )

    if scope_type == "document" or len({c.document_id for c in ranked}) <= 1:
        selected = ranked[:resolved_top_k]
    else:
        doc_cap = max_per_document
        if doc_cap is None:
            distinct_docs = len({c.document_id for c in ranked})
            doc_cap = max(2, math.ceil(resolved_top_k / max(1, min(distinct_docs, 3))))

        per_doc_counts: dict[UUID, int] = {}
        selected: list[RetrievedChunk] = []
        deferred: list[RetrievedChunk] = []

        for chunk in ranked:
            count = per_doc_counts.get(chunk.document_id, 0)
            if count < doc_cap and len(selected) < resolved_top_k:
                selected.append(chunk)
                per_doc_counts[chunk.document_id] = count + 1
            else:
                deferred.append(chunk)

        for chunk in deferred:
            if len(selected) >= resolved_top_k:
                break
            selected.append(chunk)

    stats = {
        "semantic_hits": len(semantic_hits),
        "keyword_hits": len(keyword_hits),
        "hybrid_selected": len(selected),
        "distinct_documents": len({c.document_id for c in selected}),
    }
    return selected, stats


def expand_with_neighbor_chunks(
    db: Session,
    user: AuthenticatedUser,
    chunks: list[RetrievedChunk],
    window: int = 1,
    max_extra: int = 4,
) -> list[RetrievedChunk]:
    """Fetch adjacent user-owned chunks within the same document to avoid mid-explanation truncation."""
    if not chunks or window <= 0 or max_extra <= 0:
        return list(chunks)

    apply_rls_context(db, user.id, user.email)
    existing_ids = {c.chunk_id for c in chunks}
    doc_ids = list({c.document_id for c in chunks})
    wanted_pairs: set[tuple[UUID, int]] = set()
    for chunk in chunks:
        for offset in range(-window, window + 1):
            if offset == 0:
                continue
            target_idx = chunk.chunk_index + offset
            if target_idx >= 0:
                wanted_pairs.add((chunk.document_id, target_idx))

    if not wanted_pairs:
        return list(chunks)

    rows = db.execute(
        select(DocumentChunk, Document)
        .join(
            Document,
            (Document.id == DocumentChunk.document_id) & (Document.user_id == user.id),
        )
        .where(
            DocumentChunk.user_id == user.id,
            DocumentChunk.document_id.in_(doc_ids),
            Document.processing_status.in_(COMPLETED_STATUSES),
        )
    ).all()

    extras: list[RetrievedChunk] = []
    for row, doc in rows:
        if row.id in existing_ids:
            continue
        if (row.document_id, row.chunk_index) not in wanted_pairs:
            continue
        if not row.content or not row.content.strip():
            continue
        extras.append(
            RetrievedChunk(
                chunk_id=row.id,
                document_id=doc.id,
                document_title=doc.title,
                filename=doc.original_filename,
                chunk_index=row.chunk_index,
                page_number=row.page_number,
                content=row.content.strip(),
                matched_by=["neighbor"],
            )
        )
        if len(extras) >= max_extra:
            break

    if not extras:
        return list(chunks)

    doc_order: dict[UUID, int] = {}
    for c in chunks:
        if c.document_id not in doc_order:
            doc_order[c.document_id] = len(doc_order)
    combined = list(chunks) + extras
    combined.sort(key=lambda c: (doc_order.get(c.document_id, 999), c.chunk_index))
    return combined


def hybrid_search(
    db: Session,
    user: AuthenticatedUser,
    query: str,
    settings: Settings,
    top_k: int | None = None,
    scope_type: str = "all",
    scope_id: UUID | None = None,
    model_override=None,
) -> tuple[list[RetrievedChunk], dict[str, int]]:
    """Execute semantic + keyword retrieval and fuse them via RRF."""
    resolved_top_k = top_k or settings.RETRIEVAL_TOP_K
    candidate_limit = max(settings.RETRIEVAL_CANDIDATE_LIMIT, resolved_top_k * 2)

    semantic_hits = semantic_search(
        db=db,
        user=user,
        query=query,
        settings=settings,
        limit=candidate_limit,
        scope_type=scope_type,
        scope_id=scope_id,
        model_override=model_override,
    )
    keyword_hits = keyword_search(
        db=db,
        user=user,
        query=query,
        settings=settings,
        limit=candidate_limit,
        scope_type=scope_type,
        scope_id=scope_id,
    )
    fused = merge_hybrid_results(
        semantic_hits=semantic_hits,
        keyword_hits=keyword_hits,
        top_k=resolved_top_k,
        rrf_k=settings.RETRIEVAL_RRF_K,
    )
    stats = {
        "semantic_hits": len(semantic_hits),
        "keyword_hits": len(keyword_hits),
        "hybrid_selected": len(fused),
    }
    return fused, stats
