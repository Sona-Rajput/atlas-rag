"""Repository for session document metadata persistence."""

from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from atlas_rag.db.models import IngestionStatus, SessionDocumentRecord


class DocumentRepository:
    """Data access layer for the session_documents table."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def create(self, record: SessionDocumentRecord) -> SessionDocumentRecord:
        """Persist a new document metadata record."""
        self._db.add(record)
        await self._db.commit()
        await self._db.refresh(record)
        return record

    async def count_for_session(self, session_id: UUID) -> int:
        """Count non-failed documents in a session for quota checks."""
        stmt = select(func.count(SessionDocumentRecord.document_id)).where(
            SessionDocumentRecord.session_id == session_id,
            SessionDocumentRecord.ingestion_status != IngestionStatus.FAILED,
        )
        result = await self._db.execute(stmt)
        return int(result.scalar_one())

    async def list_for_session(
        self,
        session_id: UUID,
        user_id: str,
    ) -> list[SessionDocumentRecord]:
        """List all documents belonging to a user's session."""
        stmt = (
            select(SessionDocumentRecord)
            .where(
                SessionDocumentRecord.session_id == session_id,
                SessionDocumentRecord.user_id == user_id,
            )
            .order_by(SessionDocumentRecord.created_at.asc())
        )
        result = await self._db.execute(stmt)
        return list(result.scalars().all())

    async def get_for_session(
        self,
        session_id: UUID,
        document_id: UUID,
        user_id: str,
    ) -> SessionDocumentRecord | None:
        """Fetch a document if it belongs to both session_id and user_id."""
        stmt = select(SessionDocumentRecord).where(
            SessionDocumentRecord.document_id == document_id,
            SessionDocumentRecord.session_id == session_id,
            SessionDocumentRecord.user_id == user_id,
        )
        result = await self._db.execute(stmt)
        return result.scalar_one_or_none()

    async def mark_ready(self, document_id: UUID, *, chunk_count: int) -> None:
        """Mark a document ingestion as READY with indexed chunk count."""
        stmt = (
            update(SessionDocumentRecord)
            .where(SessionDocumentRecord.document_id == document_id)
            .values(
                ingestion_status=IngestionStatus.READY,
                chunk_count=chunk_count,
            )
        )
        await self._db.execute(stmt)
        await self._db.commit()

    async def mark_failed(self, document_id: UUID) -> None:
        """Mark a document ingestion as FAILED."""
        stmt = (
            update(SessionDocumentRecord)
            .where(SessionDocumentRecord.document_id == document_id)
            .values(ingestion_status=IngestionStatus.FAILED)
        )
        await self._db.execute(stmt)
        await self._db.commit()
