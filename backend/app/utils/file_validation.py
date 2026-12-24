"""File upload validation, MIME/signature checks, and safe storage path generation."""

from dataclasses import dataclass
from pathlib import Path
import re
from uuid import UUID
import zipfile
import io

from fastapi import HTTPException, status

from app.config import Settings

ALLOWED_MIME_TYPES: dict[str, set[str]] = {
    ".pdf": {"application/pdf", "application/x-pdf", "application/octet-stream"},
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/octet-stream",
        "application/zip",
    },
    ".pptx": {
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "application/octet-stream",
        "application/zip",
    },
    ".txt": {"text/plain", "application/octet-stream"},
}

CANONICAL_CONTENT_TYPES: dict[str, str] = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "txt": "text/plain; charset=utf-8",
}

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class ValidatedUpload:
    """Normalized metadata for a validated uploaded file."""

    original_filename: str
    safe_filename: str
    title: str
    file_type: str
    content_type: str
    file_size_bytes: int
    content: bytes


def sanitize_filename(filename: str) -> tuple[str, str, str]:
    """Return `(original_basename, safe_filename, title_stem)` rejecting traversal."""
    base_name = Path(filename or "").name.strip()
    if not base_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename.",
        )

    suffix = Path(base_name).suffix.lower()
    stem = Path(base_name).stem.strip()
    cleaned_stem = _SAFE_NAME_RE.sub("_", stem).strip("._-") or "document"
    cleaned_stem = cleaned_stem[:120]
    safe_filename = f"{cleaned_stem}{suffix}"
    title = stem[:300] or cleaned_stem
    return base_name, safe_filename, title


def build_user_storage_path(user_id: UUID, document_id: UUID, safe_filename: str) -> str:
    """Construct user-isolated private storage object path."""
    return f"{user_id}/{document_id}/{safe_filename}"


def _validate_file_signature(file_type: str, content: bytes) -> None:
    """Verify binary/text file signatures match the declared extension."""
    if file_type == "pdf":
        if not content.lstrip().startswith(b"%PDF-"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File content does not match a valid PDF signature.",
            )
    elif file_type in {"docx", "pptx"}:
        if not content.startswith(b"PK"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File content does not match a valid {file_type.upper()} archive.",
            )
        expected_prefix = "word/" if file_type == "docx" else "ppt/"
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                names = archive.namelist()
        except zipfile.BadZipFile as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"The uploaded {file_type.upper()} file is corrupted or unreadable.",
            ) from exc

        if not any(name.startswith(expected_prefix) for name in names):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded file is not a valid {file_type.upper()} document.",
            )
    elif file_type == "txt":
        if b"\x00" in content[:4096]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Binary files cannot be uploaded as .txt documents.",
            )


def validate_uploaded_file(
    filename: str | None,
    content_type: str | None,
    content: bytes,
    settings: Settings,
) -> ValidatedUpload:
    """Validate extension, MIME type, non-empty payload, size limit, and file signature."""
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing filename in upload.",
        )

    original_name, safe_filename, title = sanitize_filename(filename)
    ext = Path(original_name).suffix.lower()

    if ext not in settings.allowed_extensions_list:
        allowed = ", ".join(settings.allowed_extensions_list)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{ext or 'unknown'}'. Allowed formats: {allowed}.",
        )

    normalized_mime = (content_type or "").split(";")[0].strip().lower()
    allowed_mimes = ALLOWED_MIME_TYPES.get(ext, set())
    if normalized_mime and normalized_mime not in allowed_mimes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported MIME type '{normalized_mime}' for {ext} file.",
        )

    size_bytes = len(content)
    if size_bytes == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded file '{original_name}' is empty.",
        )

    if size_bytes > settings.max_upload_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"File '{original_name}' exceeds the maximum allowed size of "
                f"{settings.MAX_UPLOAD_SIZE_MB} MB."
            ),
        )

    file_type = ext.lstrip(".")
    _validate_file_signature(file_type, content)

    return ValidatedUpload(
        original_filename=original_name,
        safe_filename=safe_filename,
        title=title,
        file_type=file_type,
        content_type=CANONICAL_CONTENT_TYPES[file_type],
        file_size_bytes=size_bytes,
        content=content,
    )
