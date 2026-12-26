"""Centralized structured logging with context correlation and secret redaction."""

import json
import logging
import logging.config
import re
from datetime import UTC, datetime
from typing import Any

from atlas_rag.core.context import get_log_context

_BLOCKED_EXTRA_KEYS = frozenset(
    {
        "authorization",
        "api_key",
        "aws_secret_access_key",
        "aws_session_token",
        "chunk_text",
        "content",
        "embedding",
        "file_bytes",
        "password",
        "pinecone_api_key",
        "secret",
        "text",
        "token",
        "values",
    }
)

_SENSITIVE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"\b(pcsk_|sk-|AKIA)[A-Za-z0-9\-_]{8,}\b"), "[REDACTED]"),
    (
        re.compile(
            r"(api[_-]?key|secret|password|token)(\s*[=:]\s*)([^\s,;\"']+)",
            re.IGNORECASE,
        ),
        r"\1\2[REDACTED]",
    ),
)

_STANDARD_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)


def redact_sensitive_text(value: str) -> str:
    """Scrub known credential and token patterns from log text."""
    result = value
    for pattern, replacement in _SENSITIVE_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


class ContextAndRedactionFilter(logging.Filter):
    """Inject correlation IDs and redact sensitive data from every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        for key, value in get_log_context().items():
            if not hasattr(record, key):
                setattr(record, key, value)

        if isinstance(record.msg, str):
            record.msg = redact_sensitive_text(record.msg)

        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_sensitive_text(arg) if isinstance(arg, str) else arg
                    for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: (
                        "[REDACTED]"
                        if str(k).lower() in _BLOCKED_EXTRA_KEYS
                        else redact_sensitive_text(v)
                        if isinstance(v, str)
                        else v
                    )
                    for k, v in record.args.items()
                }

        for attr_name in list(record.__dict__):
            if attr_name in _STANDARD_RECORD_ATTRS:
                continue
            if attr_name.lower() in _BLOCKED_EXTRA_KEYS:
                setattr(record, attr_name, "[REDACTED]")
            else:
                attr_val = getattr(record, attr_name)
                if isinstance(attr_val, str):
                    setattr(record, attr_name, redact_sensitive_text(attr_val))
        return True


class JsonLogFormatter(logging.Formatter):
    """Format log records as single-line structured JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "module": record.module,
            "message": redact_sensitive_text(record.getMessage()),
        }

        for key, value in record.__dict__.items():
            if key in _STANDARD_RECORD_ATTRS or key.startswith("_"):
                continue
            payload[key] = value

        if record.exc_info:
            payload["exception"] = redact_sensitive_text(self.formatException(record.exc_info))

        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Configure root and application loggers using standard logging.config."""
    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "filters": {
                "context_redaction": {
                    "()": "atlas_rag.core.logging.ContextAndRedactionFilter",
                }
            },
            "formatters": {
                "json": {
                    "()": "atlas_rag.core.logging.JsonLogFormatter",
                }
            },
            "handlers": {
                "console": {
                    "class": "logging.StreamHandler",
                    "formatter": "json",
                    "filters": ["context_redaction"],
                    "stream": "ext://sys.stdout",
                }
            },
            "root": {
                "level": level.upper(),
                "handlers": ["console"],
            },
            "loggers": {
                "uvicorn.access": {"level": "WARNING", "propagate": True},
                "botocore": {"level": "WARNING", "propagate": True},
                "urllib3": {"level": "WARNING", "propagate": True},
            },
        }
    )


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger."""
    return logging.getLogger(name)
