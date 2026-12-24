"""Semantic, keyword, and hybrid search endpoints scoped to the authenticated user."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database.session import get_db
from app.schemas.search import SearchRequest, SearchResponse, SearchResultItem
from app.services import retrieval_service
from app.utils.auth import AuthenticatedUser, get_current_user

router = APIRouter(prefix="/search", tags=["Search"])


@router.post("", response_model=SearchResponse, summary="Search document chunks")
def search_documents(
    payload: SearchRequest,
    current_user: AuthenticatedUser = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> SearchResponse:
    """Run semantic vector search, PostgreSQL keyword search, or hybrid RRF retrieval."""
    if payload.mode == "semantic":
        hits = retrieval_service.semantic_search(
            db=db,
            user=current_user,
            query=payload.query,
            settings=settings,
            limit=payload.top_k,
            scope_type=payload.scope_type,
            scope_id=payload.scope_id,
        )
    elif payload.mode == "keyword":
        hits = retrieval_service.keyword_search(
            db=db,
            user=current_user,
            query=payload.query,
            settings=settings,
            limit=payload.top_k,
            scope_type=payload.scope_type,
            scope_id=payload.scope_id,
        )
    else:
        hits, _ = retrieval_service.hybrid_search(
            db=db,
            user=current_user,
            query=payload.query,
            settings=settings,
            top_k=payload.top_k,
            scope_type=payload.scope_type,
            scope_id=payload.scope_id,
        )

    results = [
        SearchResultItem(
            chunk_id=item.chunk_id,
            document_id=item.document_id,
            document_title=item.document_title,
            filename=item.filename,
            chunk_index=item.chunk_index,
            page_number=item.page_number,
            excerpt=retrieval_service.make_excerpt(item.content, max_chars=280),
            content=item.content,
            semantic_score=item.semantic_score,
            keyword_score=item.keyword_score,
            hybrid_score=item.hybrid_score,
            matched_by=item.matched_by,
        )
        for item in hits
    ]
    return SearchResponse(
        query=payload.query,
        mode=payload.mode,
        total=len(results),
        results=results,
    )
