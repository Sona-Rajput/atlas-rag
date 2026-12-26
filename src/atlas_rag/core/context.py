"""Request and operation correlation context stored in contextvars."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)
session_id_var: ContextVar[str | None] = ContextVar("session_id", default=None)
user_id_var: ContextVar[str | None] = ContextVar("user_id", default=None)
document_id_var: ContextVar[str | None] = ContextVar("document_id", default=None)


def get_log_context() -> dict[str, str]:
    """Return all currently bound non-empty correlation identifiers."""
    ctx: dict[str, str] = {}
    if request_id := request_id_var.get():
        ctx["request_id"] = request_id
    if session_id := session_id_var.get():
        ctx["session_id"] = session_id
    if user_id := user_id_var.get():
        ctx["user_id"] = user_id
    if document_id := document_id_var.get():
        ctx["document_id"] = document_id
    return ctx


@contextmanager
def log_context(
    *,
    request_id: str | None = None,
    session_id: str | None = None,
    user_id: str | None = None,
    document_id: str | None = None,
) -> Iterator[None]:
    """Temporarily bind correlation identifiers to the current execution context."""
    tokens = []
    if request_id is not None:
        tokens.append((request_id_var, request_id_var.set(request_id)))
    if session_id is not None:
        tokens.append((session_id_var, session_id_var.set(session_id)))
    if user_id is not None:
        tokens.append((user_id_var, user_id_var.set(user_id)))
    if document_id is not None:
        tokens.append((document_id_var, document_id_var.set(document_id)))
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)
