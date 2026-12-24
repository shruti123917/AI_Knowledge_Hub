"""Supabase Auth JWT verification and user extraction utilities."""

import logging
from uuid import UUID

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import httpx
from pydantic import BaseModel

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

bearer_scheme = HTTPBearer(auto_error=False)


class AuthenticatedUser(BaseModel):
    """Verified user identity extracted from a Supabase Auth access token."""

    id: UUID
    email: str | None = None
    role: str | None = None


def verify_supabase_token(
    token: str,
    settings: Settings,
    http_client: httpx.Client | None = None,
) -> AuthenticatedUser:
    """Verify a Supabase Auth access token against Supabase `/auth/v1/user`."""
    cleaned_token = token.strip()
    if not cleaned_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token is missing.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    supabase_url = settings.SUPABASE_URL.strip().rstrip("/")
    api_key = settings.supabase_auth_key
    if not supabase_url or not api_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Supabase authentication is not configured on the server.",
        )

    auth_endpoint = f"{supabase_url}/auth/v1/user"
    headers = {
        "Authorization": f"Bearer {cleaned_token}",
        "apikey": api_key,
    }

    try:
        if http_client is not None:
            response = http_client.get(auth_endpoint, headers=headers)
        else:
            with httpx.Client(timeout=8.0) as client:
                response = client.get(auth_endpoint, headers=headers)
    except httpx.HTTPError as exc:
        logger.warning("Failed to contact Supabase Auth service: %s", exc.__class__.__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service is temporarily unavailable.",
        ) from exc

    if response.status_code in (status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if response.status_code != status.HTTP_200_OK:
        logger.warning("Unexpected Supabase Auth status code: %s", response.status_code)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Authentication verification failed.",
        )

    try:
        payload = response.json()
        user_id = UUID(str(payload["id"]))
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid user claims returned by authentication provider.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    return AuthenticatedUser(
        id=user_id,
        email=payload.get("email"),
        role=payload.get("role"),
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> AuthenticatedUser:
    """FastAPI dependency returning the verified authenticated Supabase user."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return verify_supabase_token(credentials.credentials, settings)
