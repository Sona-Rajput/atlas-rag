"""Shared API schemas."""

from pydantic import BaseModel


class ErrorResponse(BaseModel):
    """Consistent structured HTTP error response payload."""

    error_code: str
    message: str
    request_id: str | None = None
