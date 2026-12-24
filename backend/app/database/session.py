"""SQLAlchemy database engine, session management, and RLS context helpers."""

from collections.abc import Generator
import json
import logging
from threading import Lock
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse
from uuid import UUID

from fastapi import Depends, HTTPException, status
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_ENGINE_CACHE: dict[str, Engine] = {}
_ENGINE_LOCK = Lock()


def normalize_database_url(raw_url: str) -> str:
    """Normalize PostgreSQL URLs for SQLAlchemy + psycopg and enforce SSL for remote hosts."""
    url = raw_url.strip()
    if not url:
        return ""

    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://"):]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://"):]
    elif url.startswith("postgresql+psycopg2://"):
        url = "postgresql+psycopg://" + url[len("postgresql+psycopg2://"):]

    if url.startswith("postgresql+psycopg://"):
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        is_local = host in {"localhost", "127.0.0.1", "::1"}
        query = parse_qs(parsed.query, keep_blank_values=True)
        if not is_local and "sslmode" not in query:
            query["sslmode"] = ["require"]
            new_query = urlencode(query, doseq=True)
            url = urlunparse(parsed._replace(query=new_query))

    return url


def get_engine(settings: Settings) -> Engine:
    """Return a cached SQLAlchemy Engine for the configured DATABASE_URL."""
    normalized_url = normalize_database_url(settings.DATABASE_URL)
    if not normalized_url:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connection is not configured (DATABASE_URL is empty).",
        )

    with _ENGINE_LOCK:
        engine = _ENGINE_CACHE.get(normalized_url)
        if engine is None:
            is_postgres = normalized_url.startswith("postgresql+psycopg://")
            connect_args = {"connect_timeout": 15, "prepare_threshold": None} if is_postgres else {}
            engine = create_engine(
                normalized_url,
                pool_pre_ping=True,
                pool_recycle=300,
                connect_args=connect_args,
            )
            _ENGINE_CACHE[normalized_url] = engine
        return engine


def dispose_engines() -> None:
    """Dispose all cached SQLAlchemy engines (used on shutdown or test cleanup)."""
    with _ENGINE_LOCK:
        for engine in _ENGINE_CACHE.values():
            engine.dispose()
        _ENGINE_CACHE.clear()


def get_session_factory(settings: Settings) -> sessionmaker[Session]:
    """Create a SQLAlchemy sessionmaker bound to the configured engine."""
    engine = get_engine(settings)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_db(settings: Settings = Depends(get_settings)) -> Generator[Session, None, None]:
    """FastAPI dependency yielding a transactional SQLAlchemy Session."""
    session_factory = get_session_factory(settings)
    db = session_factory()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def apply_rls_context(db: Session, user_id: UUID, email: str | None = None) -> None:
    """Populate PostgreSQL transaction-local JWT claim settings for Supabase RLS policies."""
    bind = db.get_bind()
    if bind is None or bind.dialect.name != "postgresql":
        return

    claims = json.dumps({"sub": str(user_id), "role": "authenticated", "email": email})
    db.execute(
        text(
            "SELECT "
            "set_config('request.jwt.claim.sub', :uid, true), "
            "set_config('request.jwt.claim.role', 'authenticated', true), "
            "set_config('request.jwt.claims', :claims, true)"
        ),
        {"uid": str(user_id), "claims": claims},
    )


def check_database_connection(settings: Settings) -> tuple[bool, str]:
    """Test live PostgreSQL connectivity without exposing connection credentials."""
    if not settings.is_database_configured:
        return False, "DATABASE_URL is not configured."

    try:
        engine = get_engine(settings)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, "Connected to PostgreSQL"
    except SQLAlchemyError as exc:
        logger.warning("Database connectivity check failed: %s", exc.__class__.__name__)
        return False, "Unable to connect to PostgreSQL database."
    except Exception as exc:
        logger.warning("Unexpected error during database check: %s", exc.__class__.__name__)
        return False, "Database connectivity check encountered an error."
