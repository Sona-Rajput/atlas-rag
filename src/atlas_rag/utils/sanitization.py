"""Filename sanitization and file content-type validation utilities."""

import os
import re
from pathlib import PurePosixPath

from atlas_rag.core.exceptions import UnsupportedFileTypeError

_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_ALLOWED_EXTENSIONS = frozenset({".pdf", ".txt", ".md", ".csv", ".json"})
_ALLOWED_MIME_TYPES = frozenset(
    {
        "application/pdf",
        "text/plain",
        "text/markdown",
        "text/x-markdown",
        "text/csv",
        "application/json",
        "application/octet-stream",
    }
)


def sanitize_filename(filename: str | None, max_length: int = 128) -> str:
    """Sanitize a client-provided filename to prevent path traversal and unsafe S3 keys."""
    if not filename or not filename.strip():
        return "document"

    cleaned = filename.replace("\x00", "").replace("\\", "/")
    base = PurePosixPath(cleaned).name.strip()
    if base in {"", ".", ".."}:
        return "document"

    stem, ext = os.path.splitext(base)
    safe_stem = _UNSAFE_FILENAME_CHARS.sub("_", stem).strip("._-") or "document"
    safe_ext = _UNSAFE_FILENAME_CHARS.sub("", ext.lower())
    if len(safe_ext) > 16:
        safe_ext = ""

    max_stem_len = max(1, max_length - len(safe_ext))
    return f"{safe_stem[:max_stem_len]}{safe_ext}"


def validate_document_bytes(
    filename: str,
    content_type: str | None,
    data: bytes,
) -> str:
    """Validate extension, MIME header, and magic bytes; return canonical MIME type."""
    _, ext = os.path.splitext(filename.lower())
    if ext not in _ALLOWED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file extension '{ext or 'none'}'.",
            context={"extension": ext},
        )

    normalized_mime = (content_type or "application/octet-stream").split(";")[0].strip().lower()
    if normalized_mime not in _ALLOWED_MIME_TYPES:
        raise UnsupportedFileTypeError(
            f"Unsupported MIME type '{normalized_mime}'.",
            context={"content_type": normalized_mime},
        )

    if ext == ".pdf":
        if not data.lstrip().startswith(b"%PDF-"):
            raise UnsupportedFileTypeError("File content does not match PDF signature.")
        return "application/pdf"

    if b"\x00" in data:
        raise UnsupportedFileTypeError("Text document contains invalid binary null bytes.")

    try:
        data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UnsupportedFileTypeError(
            "Text document must be valid UTF-8.",
            cause=exc,
        ) from exc

    mime_by_ext = {
        ".txt": "text/plain",
        ".md": "text/markdown",
        ".csv": "text/csv",
        ".json": "application/json",
    }
    return mime_by_ext[ext]
