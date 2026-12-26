"""Unit tests for configuration validation, exceptions, logging, and utilities."""

import json
import logging

import pytest
from pydantic import ValidationError

from atlas_rag.core.config import Settings
from atlas_rag.core.context import log_context
from atlas_rag.core.exceptions import (
    PartialCleanupError,
    SessionExpiredError,
    SessionNotFoundError,
    UnsupportedFileTypeError,
)
from atlas_rag.core.logging import ContextAndRedactionFilter, JsonLogFormatter
from atlas_rag.utils.chunking import chunk_text
from atlas_rag.utils.retry import retry_sync
from atlas_rag.utils.sanitization import sanitize_filename, validate_document_bytes


def test_settings_validation() -> None:
    with pytest.raises(ValidationError):
        Settings(log_level="VERBOSE")

    with pytest.raises(ValidationError):
        Settings(chunk_size_chars=500, chunk_overlap_chars=500)

    settings = Settings(s3_endpoint_url="   ", max_upload_size_mb=10)
    assert settings.s3_endpoint_url is None
    assert settings.max_upload_size_bytes == 10 * 1024 * 1024


def test_exception_hierarchy_preserves_cause_and_status() -> None:
    root = RuntimeError("socket timeout")
    err = PartialCleanupError(
        "Pinecone step failed",
        s3_cleaned=True,
        pinecone_cleaned=False,
        cause=root,
    )
    assert err.http_status == 500
    assert err.error_code == "PARTIAL_CLEANUP_FAILED"
    assert err.cause is root
    assert err.s3_cleaned is True
    assert err.pinecone_cleaned is False
    assert SessionNotFoundError().http_status == 404
    assert SessionExpiredError().http_status == 410


def test_json_logging_redacts_secrets_and_injects_context() -> None:
    flt = ContextAndRedactionFilter()
    formatter = JsonLogFormatter()

    with log_context(request_id="req-1", session_id="sess-1", user_id="usr-1"):
        record = logging.LogRecord(
            name="atlas_rag.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Calling upstream with Bearer mysecrettoken123 and pcsk_abc123456789",
            args=(),
            exc_info=None,
        )
        record.text = "sensitive document body"
        record.api_key = "sk-live-secret-123456"
        assert flt.filter(record) is True
        formatted = json.loads(formatter.format(record))

    assert formatted["request_id"] == "req-1"
    assert formatted["session_id"] == "sess-1"
    assert formatted["user_id"] == "usr-1"
    assert "mysecrettoken123" not in formatted["message"]
    assert "pcsk_abc123456789" not in formatted["message"]
    assert formatted["text"] == "[REDACTED]"
    assert formatted["api_key"] == "[REDACTED]"


def test_sanitize_filename_blocks_traversal_and_special_chars() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("..\\..\\secret\\report final.pdf") == "report_final.pdf"
    assert sanitize_filename("...\x00...") == "document"
    assert len(sanitize_filename("a" * 200 + ".txt", max_length=64)) <= 64


def test_validate_document_bytes_magic_bytes() -> None:
    assert (
        validate_document_bytes("doc.pdf", "application/pdf", b"%PDF-1.7\n...")
        == "application/pdf"
    )
    assert validate_document_bytes("notes.md", "text/markdown", b"# Title\nBody") == "text/markdown"

    with pytest.raises(UnsupportedFileTypeError):
        validate_document_bytes("fake.pdf", "application/pdf", b"not a pdf")

    with pytest.raises(UnsupportedFileTypeError):
        validate_document_bytes("malware.exe", "application/octet-stream", b"MZ...")

    with pytest.raises(UnsupportedFileTypeError):
        validate_document_bytes("bad.txt", "text/plain", b"abc\x00def")


def test_chunk_text_deterministic_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(120))
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=30, page_number=2)
    assert len(chunks) > 2
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.page_number == 2 for c in chunks)


def test_retry_sync_recovers_and_respects_predicate() -> None:
    attempts = {"count": 0}

    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise TimeoutError("transient")
        return "ok"

    assert retry_sync(flaky, max_attempts=3, base_delay=0.001, max_delay=0.002) == "ok"
    assert attempts["count"] == 3

    with pytest.raises(ValueError, match="fatal"):
        retry_sync(
            lambda: (_ for _ in ()).throw(ValueError("fatal")),
            max_attempts=3,
            base_delay=0.001,
            should_retry=lambda exc: isinstance(exc, TimeoutError),
        )
