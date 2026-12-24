"""API v1 router registry."""

from fastapi import APIRouter

from app.api.v1.agent import router as agent_router
from app.api.v1.chat import router as chat_router
from app.api.v1.collections import router as collections_router
from app.api.v1.dashboard import router as dashboard_router
from app.api.v1.documents import router as documents_router
from app.api.v1.health import router as health_router
from app.api.v1.research import router as research_router
from app.api.v1.search import router as search_router
from app.api.v1.study import router as study_router

api_router = APIRouter()
api_router.include_router(health_router, tags=["System"])
api_router.include_router(dashboard_router)
api_router.include_router(collections_router)
api_router.include_router(documents_router)
api_router.include_router(search_router)
api_router.include_router(chat_router)
api_router.include_router(study_router)
api_router.include_router(research_router)
api_router.include_router(agent_router)
