"""Pydantic schemas for session document endpoints."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel

from atlas_rag.db.models import IngestionStatus


class DocumentUploadResponse(BaseModel):
    """Response returned after uploading and indexing a session document."""

    document_id: UUID
    session_id: UUID
    filename: str
    size_bytes: int
    chunk_count: int
    ingestion_status: IngestionStatus
    expires_at: datetime


class DocumentSummary(BaseModel):
    """Document metadata item in session document listings."""

    document_id: UUID
    filename: str
    content_type: str
    size_bytes: int
    chunk_count: int
    ingestion_status: IngestionStatus
    created_at: datetime


class DocumentListResponse(BaseModel):
    """Response listing all documents inside an active session."""

    session_id: UUID
    documents: list[DocumentSummary]


class PresignedDownloadResponse(BaseModel):
    """Short-lived presigned URL response for document retrieval."""

    document_id: UUID
    session_id: UUID
    filename: str
    download_url: str
    expires_in_seconds: int
