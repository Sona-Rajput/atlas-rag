"""Session lifecycle, ownership validation, and sliding TTL management."""

import uuid
from datetime import UTC, datetime, timedelta
from uuid import UUID

from atlas_rag.core.config import Settings
from atlas_rag.core.exceptions import (
    SessionConflictError,
    SessionExpiredError,
    SessionNotFoundError,
)
from atlas_rag.core.logging import get_logger
from atlas_rag.db.models import SessionRecord, SessionStatus
from atlas_rag.db.repositories.session_repo import SessionRepository

logger = get_logger(__name__)


class SessionService:
    """Enforces session isolation, ownership checks, and 30-minute sliding expiration."""

    def __init__(self, repo: SessionRepository, settings: Settings) -> None:
        self._repo = repo
        self._settings = settings

    @staticmethod
    def _utcnow() -> datetime:
        return datetime.now(UTC)

    async def create_session(self, user_id: str) -> SessionRecord:
        """Mint a new server-owned UUIDv4 session for the authenticated user."""
        now = self._utcnow()
        session_id = uuid.uuid4()
        expires_at = now + timedelta(minutes=self._settings.session_ttl_minutes)
        record = SessionRecord(
            session_id=session_id,
            user_id=user_id,
            status=SessionStatus.ACTIVE,
            s3_prefix=f"sessions/{session_id}/",
            pinecone_namespace=f"sess_{session_id}",
            created_at=now,
            last_activity_at=now,
            expires_at=expires_at,
        )
        created = await self._repo.create(record)
        logger.info(
            "session_created",
            extra={"session_id": str(created.session_id), "user_id": user_id},
        )
        return created

    async def get_owned_session(self, session_id: UUID, user_id: str) -> SessionRecord:
        """Retrieve a session only if owned by user_id; otherwise raise SessionNotFoundError."""
        session = await self._repo.get_for_user(session_id, user_id)
        if session is None:
            raise SessionNotFoundError(context={"session_id": str(session_id)})

        now = self._utcnow()
        if session.status == SessionStatus.ACTIVE and session.expires_at <= now:
            await self._repo.mark_expired(session_id, now=now)
            session.status = SessionStatus.EXPIRED
            session.ended_at = now
        return session

    async def validate_active_session(self, session_id: UUID, user_id: str) -> SessionRecord:
        """Ensure session exists, belongs to user_id, and has not expired or ended."""
        session = await self.get_owned_session(session_id, user_id)
        if session.status != SessionStatus.ACTIVE:
            raise SessionExpiredError(
                context={"session_id": str(session_id), "status": session.status}
            )
        return session

    async def touch_active_session(self, session_id: UUID) -> datetime:
        """Slide session expiration window forward by configured TTL minutes."""
        now = self._utcnow()
        new_expires_at = now + timedelta(minutes=self._settings.session_ttl_minutes)
        updated = await self._repo.touch_if_active(
            session_id,
            now=now,
            expires_at=new_expires_at,
        )
        if not updated:
            raise SessionExpiredError(
                "Session expired or ended during operation.",
                context={"session_id": str(session_id)},
            )
        return new_expires_at

    async def claim_for_termination(
        self,
        session_id: UUID,
        user_id: str,
    ) -> tuple[SessionRecord, bool]:
        """Claim an owned session for immediate End Session cleanup.

        Returns (session_record, needs_cleanup). If already CLEANED_UP, returns
        (session_record, False) for idempotent DELETE handling.
        """
        session = await self.get_owned_session(session_id, user_id)
        if session.status == SessionStatus.CLEANED_UP:
            return session, False

        now = self._utcnow()
        lease_until = now + timedelta(seconds=self._settings.cleanup_lease_seconds)
        claimed = await self._repo.mark_terminating(
            session_id,
            user_id,
            now=now,
            lease_until=lease_until,
        )
        if claimed is not None:
            return claimed, True

        refreshed = await self.get_owned_session(session_id, user_id)
        if refreshed.status == SessionStatus.CLEANED_UP:
            return refreshed, False
        if refreshed.status == SessionStatus.CLEANING_UP:
            return refreshed, False
        raise SessionConflictError(
            context={"session_id": str(session_id), "status": refreshed.status}
        )
