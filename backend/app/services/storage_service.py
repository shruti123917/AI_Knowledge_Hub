"""Private Supabase Storage operations for uploaded document originals."""

import logging
from urllib.parse import quote

from fastapi import HTTPException, status
import httpx

from app.config import Settings

logger = logging.getLogger(__name__)


class StorageServiceError(Exception):
    """Raised when a Supabase Storage operation fails."""


def _storage_config(settings: Settings) -> tuple[str, str, str]:
    supabase_url = settings.SUPABASE_URL.strip().rstrip("/")
    service_key = settings.SUPABASE_SERVICE_ROLE_KEY.strip()
    bucket = settings.SUPABASE_STORAGE_BUCKET.strip() or "knowledge-documents"

    if not supabase_url or not service_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Supabase Storage is not configured (SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY required).",
        )
    return supabase_url, service_key, bucket


def _auth_headers(service_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {service_key}",
        "apikey": service_key,
    }


def _encode_object_path(storage_path: str) -> str:
    return "/".join(quote(part, safe="") for part in storage_path.strip("/").split("/"))


def ensure_private_bucket(
    settings: Settings,
    http_client: httpx.Client | None = None,
) -> None:
    """Verify the private storage bucket exists, creating it safely if missing."""
    supabase_url, service_key, bucket = _storage_config(settings)
    bucket_url = f"{supabase_url}/storage/v1/bucket/{bucket}"
    headers = _auth_headers(service_key)

    try:
        if http_client is not None:
            resp = http_client.get(bucket_url, headers=headers)
        else:
            with httpx.Client(timeout=10.0) as client:
                resp = client.get(bucket_url, headers=headers)
    except httpx.HTTPError as exc:
        raise StorageServiceError("Unable to reach Supabase Storage service.") from exc

    if resp.status_code == 200:
        return

    if resp.status_code in (400, 404):
        create_url = f"{supabase_url}/storage/v1/bucket"
        payload = {
            "id": bucket,
            "name": bucket,
            "public": False,
        }
        try:
            if http_client is not None:
                create_resp = http_client.post(create_url, headers=headers, json=payload)
            else:
                with httpx.Client(timeout=10.0) as client:
                    create_resp = client.post(create_url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise StorageServiceError("Failed to create private Supabase Storage bucket.") from exc

        if create_resp.status_code in (200, 201, 409):
            return
        raise StorageServiceError(
            f"Unable to initialize private storage bucket '{bucket}' (HTTP {create_resp.status_code})."
        )

    raise StorageServiceError(
        f"Unexpected response checking storage bucket '{bucket}' (HTTP {resp.status_code})."
    )


def upload_file_bytes(
    settings: Settings,
    storage_path: str,
    content: bytes,
    content_type: str,
    http_client: httpx.Client | None = None,
) -> str:
    """Upload raw document bytes to the private Supabase Storage bucket."""
    ensure_private_bucket(settings, http_client=http_client)
    supabase_url, service_key, bucket = _storage_config(settings)
    encoded_path = _encode_object_path(storage_path)
    object_url = f"{supabase_url}/storage/v1/object/{bucket}/{encoded_path}"

    headers = {
        **_auth_headers(service_key),
        "Content-Type": content_type,
        "x-upsert": "true",
    }

    try:
        if http_client is not None:
            resp = http_client.post(object_url, headers=headers, content=content)
        else:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(object_url, headers=headers, content=content)
    except httpx.HTTPError as exc:
        raise StorageServiceError("Network error while uploading file to Supabase Storage.") from exc

    if resp.status_code not in (200, 201):
        raise StorageServiceError(
            f"Supabase Storage upload failed with HTTP {resp.status_code}."
        )

    return storage_path


def download_file_bytes(
    settings: Settings,
    storage_path: str,
    http_client: httpx.Client | None = None,
) -> bytes:
    """Download an existing private file from Supabase Storage for reprocessing."""
    supabase_url, service_key, bucket = _storage_config(settings)
    encoded_path = _encode_object_path(storage_path)
    object_url = f"{supabase_url}/storage/v1/object/{bucket}/{encoded_path}"

    try:
        if http_client is not None:
            resp = http_client.get(object_url, headers=_auth_headers(service_key))
        else:
            with httpx.Client(timeout=30.0) as client:
                resp = client.get(object_url, headers=_auth_headers(service_key))
    except httpx.HTTPError as exc:
        raise StorageServiceError("Network error while downloading file from Supabase Storage.") from exc

    if resp.status_code == 404:
        raise StorageServiceError("Original uploaded file was not found in private storage.")
    if resp.status_code != 200:
        raise StorageServiceError(
            f"Supabase Storage download failed with HTTP {resp.status_code}."
        )

    return resp.content


def delete_file(
    settings: Settings,
    storage_path: str | None,
    http_client: httpx.Client | None = None,
) -> bool:
    """Delete an object from private Supabase Storage, returning False on partial failure."""
    if not storage_path or not storage_path.strip():
        return True

    supabase_url, service_key, bucket = _storage_config(settings)
    encoded_path = _encode_object_path(storage_path)
    object_url = f"{supabase_url}/storage/v1/object/{bucket}/{encoded_path}"

    try:
        if http_client is not None:
            resp = http_client.delete(object_url, headers=_auth_headers(service_key))
        else:
            with httpx.Client(timeout=15.0) as client:
                resp = client.delete(object_url, headers=_auth_headers(service_key))
    except httpx.HTTPError as exc:
        logger.warning("Failed to delete storage object %s: %s", storage_path, exc.__class__.__name__)
        return False

    if resp.status_code in (200, 204, 404):
        return True

    logger.warning(
        "Partial failure deleting storage object %s (HTTP %s)",
        storage_path,
        resp.status_code,
    )
    return False
