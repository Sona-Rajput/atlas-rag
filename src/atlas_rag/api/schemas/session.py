"""Pydantic schemas for session lifecycle endpoints."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel

from atlas_rag.db.models import SessionStatus


class SessionCreateResponse(BaseModel):
    """Response returned when a new session is created."""

    session_id: UUID
    status: SessionStatus
    created_at: datetime
    expires_at: datetime
    ttl_seconds: int


class SessionStatusResponse(BaseModel):
    """Response describing current session ownership state and TTL."""

    session_id: UUID
    status: SessionStatus
    created_at: datetime
    last_activity_at: datetime
    expires_at: datetime
    ended_at: datetime | None = None


class SessionDeleteResponse(BaseModel):
    """Response returned after End Session termination and cleanup."""

    session_id: UUID
    status: SessionStatus
    s3_cleaned: bool
    pinecone_cleaned: bool
