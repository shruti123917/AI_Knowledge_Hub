"""Per-user daily AI quota enforcement and concurrent agent-run guarding.

Backed by the `user_daily_usage` table (PostgreSQL/Supabase or SQLite in tests) with a
graceful in-memory fallback if the SQL migration has not yet been applied in production.
"""

from collections import defaultdict
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
import logging
import math
from threading import Lock
from typing import Iterator
from uuid import UUID

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, OperationalError, ProgrammingError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import Settings
from app.database.session import apply_rls_context
from app.models.entities import UserDailyUsage
from app.schemas.common import FeatureQuotaStatus, UserQuotaStatusResponse
from app.utils.auth import AuthenticatedUser

logger = logging.getLogger(__name__)

# Ordered feature metadata: feature_key -> (Settings field name, user-facing label)
FEATURE_LIMITS: dict[str, tuple[str, str]] = {
    "chat": ("USER_DAILY_CHAT_LIMIT", "RAG Chat"),
    "summary": ("USER_DAILY_SUMMARY_LIMIT", "Summarizer"),
    "compare": ("USER_DAILY_COMPARE_LIMIT", "Document Comparison"),
    "study": ("USER_DAILY_STUDY_LIMIT", "Study Mode"),
    "research": ("USER_DAILY_RESEARCH_LIMIT", "Research Intelligence"),
    "agent": ("USER_DAILY_AGENT_LIMIT", "Research Agent"),
}

_FALLBACK_LOCK = Lock()
_MEMORY_USAGE: dict[tuple[str, str, str], int] = defaultdict(int)
_MISSING_TABLE_WARNED = False

_AGENT_SLOTS_LOCK = Lock()
_ACTIVE_AGENT_RUNS: dict[str, int] = defaultdict(int)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_today(now: datetime | None = None) -> date:
    return (now or _utc_now()).date()


def _next_utc_midnight(now: datetime | None = None) -> datetime:
    current = now or _utc_now()
    return datetime(current.year, current.month, current.day, tzinfo=timezone.utc) + timedelta(days=1)


def _seconds_until_reset(now: datetime | None = None) -> int:
    current = now or _utc_now()
    return max(1, math.ceil((_next_utc_midnight(current) - current).total_seconds()))


def _get_feature_limit(feature: str, settings: Settings) -> tuple[int, str]:
    if feature not in FEATURE_LIMITS:
        raise ValueError(f"Unknown quota feature '{feature}'.")
    setting_attr, label = FEATURE_LIMITS[feature]
    return max(0, int(getattr(settings, setting_attr))), label


def _is_missing_table_error(exc: SQLAlchemyError) -> bool:
    msg = str(exc).lower()
    return "user_daily_usage" in msg and (
        "does not exist" in msg
        or "no such table" in msg
        or "undefined_table" in msg
        or "relation" in msg
    )


def _warn_missing_table_once() -> None:
    global _MISSING_TABLE_WARNED
    if not _MISSING_TABLE_WARNED:
        _MISSING_TABLE_WARNED = True
        logger.warning(
            "Table 'user_daily_usage' not found; using in-memory per-user quota fallback. "
            "Apply backend/app/database/migrations/006_user_daily_quotas.sql to persist quotas."
        )


def reset_quota_state() -> None:
    """Clear in-memory fallback counters and active agent slots (used by tests)."""
    global _MISSING_TABLE_WARNED
    with _FALLBACK_LOCK:
        _MEMORY_USAGE.clear()
        _MISSING_TABLE_WARNED = False
    with _AGENT_SLOTS_LOCK:
        _ACTIVE_AGENT_RUNS.clear()


def _raise_quota_exceeded(label: str, limit: int, now: datetime) -> None:
    retry_after = _seconds_until_reset(now)
    raise HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail=(
            f"Daily {label} limit reached ({limit}/{limit}). "
            "Quota resets daily at 00:00 UTC."
        ),
        headers={"Retry-After": str(retry_after)},
    )


def _consume_in_memory(user_id: UUID, usage_date: date, feature: str, limit: int, label: str, now: datetime) -> int:
    key = (str(user_id), usage_date.isoformat(), feature)
    with _FALLBACK_LOCK:
        used = _MEMORY_USAGE.get(key, 0)
        if used >= limit:
            _raise_quota_exceeded(label, limit, now)
        _MEMORY_USAGE[key] = used + 1
        return used + 1


def _refund_in_memory(user_id: UUID, usage_date: date, feature: str) -> None:
    key = (str(user_id), usage_date.isoformat(), feature)
    with _FALLBACK_LOCK:
        current = _MEMORY_USAGE.get(key, 0)
        if current > 0:
            _MEMORY_USAGE[key] = current - 1


def _get_or_create_usage_row_for_update(
    db: Session,
    user_id: UUID,
    usage_date: date,
    feature: str,
) -> UserDailyUsage:
    stmt = select(UserDailyUsage).where(
        UserDailyUsage.user_id == user_id,
        UserDailyUsage.usage_date == usage_date,
        UserDailyUsage.feature == feature,
    )
    bind = db.get_bind()
    if bind is not None and bind.dialect.name == "postgresql":
        stmt = stmt.with_for_update()

    row = db.execute(stmt).scalar_one_or_none()
    if row is not None:
        return row

    # Use a savepoint so a concurrent insert conflict rolls back only the insert.
    try:
        with db.begin_nested():
            row = UserDailyUsage(
                user_id=user_id,
                usage_date=usage_date,
                feature=feature,
                count=0,
            )
            db.add(row)
            db.flush()
        return row
    except IntegrityError:
        row = db.execute(stmt).scalar_one()
        return row


def consume_user_quota(
    db: Session,
    user: AuthenticatedUser,
    feature: str,
    settings: Settings,
    *,
    now: datetime | None = None,
) -> int:
    """Atomically increment daily usage for `(user, feature)` or raise HTTP 429 if exhausted."""
    if not settings.USER_QUOTA_ENABLED:
        return 0
    limit, label = _get_feature_limit(feature, settings)
    if limit == 0:
        return 0

    current_now = now or _utc_now()
    usage_date = _utc_today(current_now)

    try:
        apply_rls_context(db, user.id, user.email)
        row = _get_or_create_usage_row_for_update(db, user.id, usage_date, feature)
        if row.count >= limit:
            db.rollback()
            _raise_quota_exceeded(label, limit, current_now)
        row.count += 1
        row.updated_at = current_now
        db.commit()
        return row.count
    except HTTPException:
        raise
    except (ProgrammingError, OperationalError) as exc:
        db.rollback()
        if _is_missing_table_error(exc):
            _warn_missing_table_once()
            return _consume_in_memory(user.id, usage_date, feature, limit, label, current_now)
        logger.warning("Unexpected DB error checking quota for feature=%s: %s", feature, exc.__class__.__name__)
        return _consume_in_memory(user.id, usage_date, feature, limit, label, current_now)


def refund_user_quota(
    db: Session,
    user: AuthenticatedUser,
    feature: str,
    settings: Settings,
    *,
    now: datetime | None = None,
) -> None:
    """Best-effort refund of 1 daily quota unit when a request fails due to server/LLM errors."""
    if not settings.USER_QUOTA_ENABLED:
        return
    limit, _ = _get_feature_limit(feature, settings)
    if limit == 0:
        return

    usage_date = _utc_today(now)
    try:
        apply_rls_context(db, user.id, user.email)
        stmt = select(UserDailyUsage).where(
            UserDailyUsage.user_id == user.id,
            UserDailyUsage.usage_date == usage_date,
            UserDailyUsage.feature == feature,
        )
        bind = db.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            stmt = stmt.with_for_update()
        row = db.execute(stmt).scalar_one_or_none()
        if row is not None and row.count > 0:
            row.count -= 1
            row.updated_at = now or _utc_now()
            db.commit()
    except (ProgrammingError, OperationalError) as exc:
        db.rollback()
        if _is_missing_table_error(exc):
            _warn_missing_table_once()
        _refund_in_memory(user.id, usage_date, feature)
    except Exception:
        db.rollback()
        logger.debug("Skipping quota refund due to unexpected error.", exc_info=True)


def acquire_agent_slot(user_id: UUID, settings: Settings) -> None:
    """Reserve a concurrent research-agent execution slot for `user_id` or raise HTTP 429."""
    max_concurrent = max(1, int(settings.USER_MAX_CONCURRENT_AGENT_RUNS))
    key = str(user_id)
    with _AGENT_SLOTS_LOCK:
        active = _ACTIVE_AGENT_RUNS.get(key, 0)
        if active >= max_concurrent:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=(
                    f"You already have {active} active research agent run(s) in progress "
                    f"(max {max_concurrent}). Please wait for it to finish."
                ),
                headers={"Retry-After": "10"},
            )
        _ACTIVE_AGENT_RUNS[key] = active + 1


def release_agent_slot(user_id: UUID) -> None:
    """Release a previously reserved research-agent execution slot for `user_id`."""
    key = str(user_id)
    with _AGENT_SLOTS_LOCK:
        active = _ACTIVE_AGENT_RUNS.get(key, 0)
        if active <= 1:
            _ACTIVE_AGENT_RUNS.pop(key, None)
        else:
            _ACTIVE_AGENT_RUNS[key] = active - 1


def get_active_agent_runs(user_id: UUID) -> int:
    with _AGENT_SLOTS_LOCK:
        return _ACTIVE_AGENT_RUNS.get(str(user_id), 0)


@contextmanager
def agent_execution_slot(user_id: UUID, settings: Settings) -> Iterator[None]:
    """Context manager enforcing per-user concurrent research-agent limits."""
    acquire_agent_slot(user_id, settings)
    try:
        yield
    finally:
        release_agent_slot(user_id)


def get_user_quota_status(
    db: Session,
    user: AuthenticatedUser,
    settings: Settings,
    *,
    now: datetime | None = None,
) -> UserQuotaStatusResponse:
    """Return today's quota consumption and remaining allowance for the authenticated user."""
    current_now = now or _utc_now()
    usage_date = _utc_today(current_now)
    usage_by_feature: dict[str, int] = {}

    if settings.USER_QUOTA_ENABLED:
        try:
            apply_rls_context(db, user.id, user.email)
            rows = db.execute(
                select(UserDailyUsage).where(
                    UserDailyUsage.user_id == user.id,
                    UserDailyUsage.usage_date == usage_date,
                )
            ).scalars().all()
            usage_by_feature = {row.feature: int(row.count) for row in rows}
        except (ProgrammingError, OperationalError) as exc:
            db.rollback()
            if _is_missing_table_error(exc):
                _warn_missing_table_once()
            date_iso = usage_date.isoformat()
            uid = str(user.id)
            with _FALLBACK_LOCK:
                for feature_key in FEATURE_LIMITS:
                    usage_by_feature[feature_key] = _MEMORY_USAGE.get((uid, date_iso, feature_key), 0)

    features: list[FeatureQuotaStatus] = []
    for feature_key, (setting_attr, label) in FEATURE_LIMITS.items():
        limit = max(0, int(getattr(settings, setting_attr)))
        used = int(usage_by_feature.get(feature_key, 0))
        unlimited = (not settings.USER_QUOTA_ENABLED) or limit == 0
        remaining = None if unlimited else max(0, limit - used)
        features.append(
            FeatureQuotaStatus(
                feature=feature_key,
                label=label,
                used=used,
                limit=limit,
                remaining=remaining,
                unlimited=unlimited,
            )
        )

    return UserQuotaStatusResponse(
        enabled=settings.USER_QUOTA_ENABLED,
        date=usage_date.isoformat(),
        resets_at=_next_utc_midnight(current_now).isoformat(),
        active_agent_runs=get_active_agent_runs(user.id),
        max_concurrent_agent_runs=max(1, int(settings.USER_MAX_CONCURRENT_AGENT_RUNS)),
        features=features,
    )
