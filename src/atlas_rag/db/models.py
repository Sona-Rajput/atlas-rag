"""SQLAlchemy ORM models for session and document metadata."""

import uuid
from datetime import UTC, datetime
from enum import StrEnum

from sqlalchemy import BigInteger, DateTime, Enum, ForeignKey, Integer, String, Text, Uuid
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator


class UTCDateTime(TypeDecorator[datetime]):
    """Store timezone-aware UTC datetimes reliably across PostgreSQL and SQLite."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    def process_result_value(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class SessionStatus(StrEnum):
    """Lifecycle states of a document-upload session."""

    ACTIVE = "ACTIVE"
    EXPIRED = "EXPIRED"
    CLEANING_UP = "CLEANING_UP"
    CLEANED_UP = "CLEANED_UP"
    CLEANUP_FAILED = "CLEANUP_FAILED"


class IngestionStatus(StrEnum):
    """Processing states of an uploaded session document."""

    UPLOADING = "UPLOADING"
    PROCESSING = "PROCESSING"
    READY = "READY"
    FAILED = "FAILED"


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class SessionRecord(Base):
    """Authoritative metadata record for a session-isolated RAG workspace."""

    __tablename__ = "sessions"

    session_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    status: Mapped[SessionStatus] = mapped_column(
        Enum(SessionStatus, native_enum=False, length=32),
        nullable=False,
        default=SessionStatus.ACTIVE,
        index=True,
    )
    s3_prefix: Mapped[str] = mapped_column(String(255), nullable=False)
    pinecone_namespace: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    last_activity_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False, index=True)
    ended_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    s3_cleaned_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    pinecone_cleaned_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    cleanup_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cleanup_locked_until: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    last_cleanup_error: Mapped[str | None] = mapped_column(Text, nullable=True)

    documents: Mapped[list["SessionDocumentRecord"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
    )


class SessionDocumentRecord(Base):
    """Metadata record for an uploaded document scoped to a single session."""

    __tablename__ = "session_documents"

    document_id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True)
    session_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("sessions.session_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    s3_key: Mapped[str] = mapped_column(String(512), nullable=False)
    content_type: Mapped[str] = mapped_column(String(128), nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ingestion_status: Mapped[IngestionStatus] = mapped_column(
        Enum(IngestionStatus, native_enum=False, length=32),
        nullable=False,
        default=IngestionStatus.PROCESSING,
    )
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)

    session: Mapped[SessionRecord] = relationship(back_populates="documents")
