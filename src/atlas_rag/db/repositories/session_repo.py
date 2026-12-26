"""Repository for session lifecycle persistence and atomic cleanup leases."""

from datetime import datetime
from typing import Any, cast
from uuid import UUID

from sqlalchemy import CursorResult, and_, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from atlas_rag.db.models import SessionRecord, SessionStatus


class SessionRepository:
    """Data access layer for the sessions table."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def create(self, record: SessionRecord) -> SessionRecord:
        """Persist a newly created session record."""
        self._db.add(record)
        await self._db.commit()
        await self._db.refresh(record)
        return record

    async def get_by_id(self, session_id: UUID) -> SessionRecord | None:
        """Fetch a session record by primary key."""
        stmt = select(SessionRecord).where(SessionRecord.session_id == session_id)
        result = await self._db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_for_user(self, session_id: UUID, user_id: str) -> SessionRecord | None:
        """Fetch a session only if owned by user_id."""
        stmt = select(SessionRecord).where(
            SessionRecord.session_id == session_id,
            SessionRecord.user_id == user_id,
        )
        result = await self._db.execute(stmt)
        return result.scalar_one_or_none()

    async def touch_if_active(
        self,
        session_id: UUID,
        *,
        now: datetime,
        expires_at: datetime,
    ) -> bool:
        """Atomically slide last_activity_at and expires_at if session is still active."""
        stmt = (
            update(SessionRecord)
            .where(
                SessionRecord.session_id == session_id,
                SessionRecord.status == SessionStatus.ACTIVE,
                SessionRecord.expires_at > now,
            )
            .values(last_activity_at=now, expires_at=expires_at)
        )
        result = cast(CursorResult[Any], await self._db.execute(stmt))
        await self._db.commit()
        return (result.rowcount or 0) > 0

    async def mark_expired(self, session_id: UUID, *, now: datetime) -> bool:
        """Transition an expired active session to EXPIRED."""
        stmt = (
            update(SessionRecord)
            .where(
                SessionRecord.session_id == session_id,
                SessionRecord.status == SessionStatus.ACTIVE,
                SessionRecord.expires_at <= now,
            )
            .values(status=SessionStatus.EXPIRED, ended_at=now)
        )
        result = cast(CursorResult[Any], await self._db.execute(stmt))
        await self._db.commit()
        return (result.rowcount or 0) > 0

    async def mark_terminating(
        self,
        session_id: UUID,
        user_id: str,
        *,
        now: datetime,
        lease_until: datetime,
    ) -> SessionRecord | None:
        """Atomically claim a session for immediate termination on End Session."""
        stmt = (
            update(SessionRecord)
            .where(
                SessionRecord.session_id == session_id,
                SessionRecord.user_id == user_id,
                SessionRecord.status.in_(
                    [
                        SessionStatus.ACTIVE,
                        SessionStatus.EXPIRED,
                        SessionStatus.CLEANUP_FAILED,
                    ]
                ),
            )
            .values(
                status=SessionStatus.CLEANING_UP,
                ended_at=now,
                cleanup_locked_until=lease_until,
                cleanup_attempts=SessionRecord.cleanup_attempts + 1,
            )
        )
        result = cast(CursorResult[Any], await self._db.execute(stmt))
        await self._db.commit()
        if (result.rowcount or 0) == 0:
            return None
        return await self.get_by_id(session_id)

    async def claim_cleanup_lease(
        self,
        session_id: UUID,
        *,
        now: datetime,
        lease_until: datetime,
        max_attempts: int,
    ) -> SessionRecord | None:
        """Acquire an exclusive cleanup lease if not currently locked or finished."""
        due_states = or_(
            and_(SessionRecord.status == SessionStatus.ACTIVE, SessionRecord.expires_at <= now),
            SessionRecord.status == SessionStatus.EXPIRED,
            and_(
                SessionRecord.status == SessionStatus.CLEANUP_FAILED,
                SessionRecord.cleanup_attempts < max_attempts,
            ),
            and_(
                SessionRecord.status == SessionStatus.CLEANING_UP,
                or_(
                    SessionRecord.cleanup_locked_until.is_(None),
                    SessionRecord.cleanup_locked_until < now,
                ),
                SessionRecord.cleanup_attempts < max_attempts,
            ),
        )
        stmt = (
            update(SessionRecord)
            .where(
                SessionRecord.session_id == session_id,
                due_states,
                or_(
                    SessionRecord.cleanup_locked_until.is_(None),
                    SessionRecord.cleanup_locked_until < now,
                ),
            )
            .values(
                status=SessionStatus.CLEANING_UP,
                ended_at=now,
                cleanup_locked_until=lease_until,
                cleanup_attempts=SessionRecord.cleanup_attempts + 1,
            )
        )
        result = cast(CursorResult[Any], await self._db.execute(stmt))
        await self._db.commit()
        if (result.rowcount or 0) == 0:
            return None
        return await self.get_by_id(session_id)

    async def list_due_for_cleanup(
        self,
        *,
        now: datetime,
        max_attempts: int,
        limit: int = 50,
    ) -> list[UUID]:
        """Return session IDs eligible for scheduled background cleanup."""
        stmt = (
            select(SessionRecord.session_id)
            .where(
                or_(
                    and_(
                        SessionRecord.status == SessionStatus.ACTIVE,
                        SessionRecord.expires_at <= now,
                    ),
                    SessionRecord.status == SessionStatus.EXPIRED,
                    and_(
                        SessionRecord.status == SessionStatus.CLEANUP_FAILED,
                        SessionRecord.cleanup_attempts < max_attempts,
                    ),
                    and_(
                        SessionRecord.status == SessionStatus.CLEANING_UP,
                        SessionRecord.cleanup_locked_until < now,
                        SessionRecord.cleanup_attempts < max_attempts,
                    ),
                )
            )
            .order_by(SessionRecord.expires_at.asc())
            .limit(limit)
        )
        result = await self._db.execute(stmt)
        return list(result.scalars().all())

    async def mark_s3_cleaned(self, session_id: UUID, *, cleaned_at: datetime) -> None:
        """Persist completion timestamp for S3 prefix deletion."""
        stmt = (
            update(SessionRecord)
            .where(SessionRecord.session_id == session_id)
            .values(s3_cleaned_at=cleaned_at)
        )
        await self._db.execute(stmt)
        await self._db.commit()

    async def mark_pinecone_cleaned(self, session_id: UUID, *, cleaned_at: datetime) -> None:
        """Persist completion timestamp for Pinecone namespace deletion."""
        stmt = (
            update(SessionRecord)
            .where(SessionRecord.session_id == session_id)
            .values(pinecone_cleaned_at=cleaned_at)
        )
        await self._db.execute(stmt)
        await self._db.commit()

    async def mark_cleaned_up(self, session_id: UUID, *, now: datetime) -> None:
        """Mark session fully cleaned up and clear lock."""
        stmt = (
            update(SessionRecord)
            .where(SessionRecord.session_id == session_id)
            .values(
                status=SessionStatus.CLEANED_UP,
                cleanup_locked_until=None,
                last_cleanup_error=None,
                ended_at=now,
            )
        )
        await self._db.execute(stmt)
        await self._db.commit()

    async def release_lease_on_error(
        self,
        session_id: UUID,
        *,
        error_message: str,
        failed_permanently: bool,
    ) -> None:
        """Release cleanup lock after an error and optionally mark CLEANUP_FAILED."""
        next_status = SessionStatus.CLEANUP_FAILED if failed_permanently else SessionStatus.EXPIRED
        stmt = (
            update(SessionRecord)
            .where(SessionRecord.session_id == session_id)
            .values(
                status=next_status,
                cleanup_locked_until=None,
                last_cleanup_error=error_message[:2000],
            )
        )
        await self._db.execute(stmt)
        await self._db.commit()
