"""Pydantic schemas for session-scoped RAG query endpoints."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """User query payload scoped to a session."""

    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)


class CitationItem(BaseModel):
    """Source citation referencing an indexed document chunk."""

    document_id: str
    filename: str
    chunk_index: int
    score: float


class QueryResponse(BaseModel):
    """Structured RAG response returned to the caller."""

    session_id: UUID
    answer: str
    citations: list[CitationItem]
    expires_at: datetime
