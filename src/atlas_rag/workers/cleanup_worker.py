"""Idempotent session cleanup worker handling S3 and Pinecone deletion."""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

from atlas_rag.core.config import Settings
from atlas_rag.core.context import log_context
from atlas_rag.core.exceptions import CleanupError, PartialCleanupError
from atlas_rag.core.logging import get_logger
from atlas_rag.db.models import SessionRecord, SessionStatus
from atlas_rag.db.repositories.session_repo import SessionRepository
from atlas_rag.services.pinecone_store import PineconeVectorStore
from atlas_rag.services.s3_storage import S3StorageService

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class CleanupResult:
    """Outcome of a single session cleanup execution."""

    session_id: UUID
    status: SessionStatus
    s3_cleaned: bool
    pinecone_cleaned: bool
    deleted_s3_versions: int = 0


class SessionCleanupWorker:
    """Performs idempotent, verified deletion of S3 prefixes and Pinecone namespaces."""

    def __init__(
        self,
        *,
        session_repo: SessionRepository,
        s3_storage: S3StorageService,
        pinecone_store: PineconeVectorStore,
        settings: Settings,
    ) -> None:
        self._repo = session_repo
        self._s3 = s3_storage
        self._pinecone = pinecone_store
        self._settings = settings

    @staticmethod
    def _utcnow() -> datetime:
        return datetime.now(UTC)

    async def cleanup_session(
        self,
        session: SessionRecord,
    ) -> CleanupResult:
        """Execute S3 + Pinecone cleanup on an already-claimed SessionRecord."""
        with log_context(session_id=str(session.session_id), user_id=session.user_id):
            s3_done = session.s3_cleaned_at is not None
            pinecone_done = session.pinecone_cleaned_at is not None
            deleted_versions = 0

            try:
                if not s3_done:
                    deleted_versions = await self._s3.purge_session_prefix(session.s3_prefix)
                    await self._repo.mark_s3_cleaned(
                        session.session_id,
                        cleaned_at=self._utcnow(),
                    )
                    s3_done = True

                if not pinecone_done:
                    await self._pinecone.purge_namespace(session.pinecone_namespace)
                    await self._repo.mark_pinecone_cleaned(
                        session.session_id,
                        cleaned_at=self._utcnow(),
                    )
                    pinecone_done = True

                await self._repo.mark_cleaned_up(session.session_id, now=self._utcnow())
                logger.info(
                    "session_cleanup_completed",
                    extra={"deleted_s3_versions": deleted_versions},
                )
                return CleanupResult(
                    session_id=session.session_id,
                    status=SessionStatus.CLEANED_UP,
                    s3_cleaned=True,
                    pinecone_cleaned=True,
                    deleted_s3_versions=deleted_versions,
                )
            except Exception as exc:
                exhausted = session.cleanup_attempts >= self._settings.cleanup_max_attempts
                await self._repo.release_lease_on_error(
                    session.session_id,
                    error_message=f"{type(exc).__name__}: {exc}",
                    failed_permanently=exhausted,
                )
                logger.error(
                    "session_cleanup_failed",
                    extra={
                        "attempt": session.cleanup_attempts,
                        "max_attempts": self._settings.cleanup_max_attempts,
                        "s3_cleaned": s3_done,
                        "pinecone_cleaned": pinecone_done,
                        "failed_permanently": exhausted,
                        "error_type": type(exc).__name__,
                    },
                    exc_info=True,
                )
                if s3_done != pinecone_done:
                    raise PartialCleanupError(
                        "Session cleanup partially failed and is queued for retry.",
                        s3_cleaned=s3_done,
                        pinecone_cleaned=pinecone_done,
                        cause=exc,
                        context={"session_id": str(session.session_id)},
                    ) from exc
                raise CleanupError(
                    "Session cleanup failed.",
                    cause=exc,
                    context={"session_id": str(session.session_id)},
                ) from exc

    async def process_due_session(self, session_id: UUID) -> CleanupResult | None:
        """Attempt to claim lease and clean up a single due session."""
        now = self._utcnow()
        lease_until = now + timedelta(seconds=self._settings.cleanup_lease_seconds)
        claimed = await self._repo.claim_cleanup_lease(
            session_id,
            now=now,
            lease_until=lease_until,
            max_attempts=self._settings.cleanup_max_attempts,
        )
        if claimed is None:
            return None
        return await self.cleanup_session(claimed)

    async def run_due_cleanups(self, *, limit: int = 50) -> list[CleanupResult]:
        """Sweep all expired or retryable sessions up to limit."""
        now = self._utcnow()
        due_ids = await self._repo.list_due_for_cleanup(
            now=now,
            max_attempts=self._settings.cleanup_max_attempts,
            limit=limit,
        )
        if not due_ids:
            return []

        results: list[CleanupResult] = []
        for session_id in due_ids:
            try:
                result = await self.process_due_session(session_id)
                if result is not None:
                    results.append(result)
            except CleanupError:
                # Already logged and recorded in DB; continue processing other sessions.
                continue
        return results
