"""Session creation, inspection, heartbeat, and End Session cleanup endpoints."""

from uuid import UUID

from fastapi import APIRouter, Depends, Response, status

from atlas_rag.api.dependencies import (
    get_app_settings,
    get_cleanup_worker,
    get_current_user,
    get_session_service,
)
from atlas_rag.api.schemas.session import (
    SessionCreateResponse,
    SessionDeleteResponse,
    SessionStatusResponse,
)
from atlas_rag.core.config import Settings
from atlas_rag.core.context import log_context
from atlas_rag.core.exceptions import PartialCleanupError
from atlas_rag.core.security import AuthUser
from atlas_rag.db.models import SessionStatus
from atlas_rag.services.session_service import SessionService
from atlas_rag.workers.cleanup_worker import SessionCleanupWorker

router = APIRouter(prefix="/api/v1/sessions", tags=["sessions"])


@router.post("", status_code=status.HTTP_201_CREATED, response_model=SessionCreateResponse)
async def create_session(
    current_user: AuthUser = Depends(get_current_user),
    session_service: SessionService = Depends(get_session_service),
    settings: Settings = Depends(get_app_settings),
) -> SessionCreateResponse:
    """Create a new isolated document-upload session with a server-minted UUID."""
    session = await session_service.create_session(current_user.user_id)
    return SessionCreateResponse(
        session_id=session.session_id,
        status=session.status,
        created_at=session.created_at,
        expires_at=session.expires_at,
        ttl_seconds=settings.session_ttl_minutes * 60,
    )


@router.get("/{session_id}", response_model=SessionStatusResponse)
async def get_session(
    session_id: UUID,
    current_user: AuthUser = Depends(get_current_user),
    session_service: SessionService = Depends(get_session_service),
) -> SessionStatusResponse:
    """Inspect session status and TTL metadata for an owned session."""
    with log_context(session_id=str(session_id), user_id=current_user.user_id):
        session = await session_service.get_owned_session(session_id, current_user.user_id)
        return SessionStatusResponse(
            session_id=session.session_id,
            status=session.status,
            created_at=session.created_at,
            last_activity_at=session.last_activity_at,
            expires_at=session.expires_at,
            ended_at=session.ended_at,
        )


@router.post("/{session_id}/heartbeat", response_model=SessionStatusResponse)
async def heartbeat_session(
    session_id: UUID,
    current_user: AuthUser = Depends(get_current_user),
    session_service: SessionService = Depends(get_session_service),
) -> SessionStatusResponse:
    """Extend an active session's 30-minute sliding inactivity TTL."""
    with log_context(session_id=str(session_id), user_id=current_user.user_id):
        await session_service.validate_active_session(session_id, current_user.user_id)
        await session_service.touch_active_session(session_id)
        session = await session_service.get_owned_session(session_id, current_user.user_id)
        return SessionStatusResponse(
            session_id=session.session_id,
            status=session.status,
            created_at=session.created_at,
            last_activity_at=session.last_activity_at,
            expires_at=session.expires_at,
            ended_at=session.ended_at,
        )


@router.delete("/{session_id}", response_model=SessionDeleteResponse)
async def delete_session(
    session_id: UUID,
    response: Response,
    current_user: AuthUser = Depends(get_current_user),
    session_service: SessionService = Depends(get_session_service),
    cleanup_worker: SessionCleanupWorker = Depends(get_cleanup_worker),
) -> SessionDeleteResponse:
    """Explicit End Session: idempotently purge S3 objects and Pinecone namespace."""
    with log_context(session_id=str(session_id), user_id=current_user.user_id):
        claimed, needs_cleanup = await session_service.claim_for_termination(
            session_id,
            current_user.user_id,
        )
        if not needs_cleanup:
            return SessionDeleteResponse(
                session_id=claimed.session_id,
                status=claimed.status,
                s3_cleaned=claimed.s3_cleaned_at is not None,
                pinecone_cleaned=claimed.pinecone_cleaned_at is not None,
            )

        try:
            result = await cleanup_worker.cleanup_session(claimed)
            return SessionDeleteResponse(
                session_id=result.session_id,
                status=result.status,
                s3_cleaned=result.s3_cleaned,
                pinecone_cleaned=result.pinecone_cleaned,
            )
        except PartialCleanupError as exc:
            # Return 202 Accepted so caller knows termination took effect and worker will retry
            response.status_code = status.HTTP_202_ACCEPTED
            return SessionDeleteResponse(
                session_id=claimed.session_id,
                status=SessionStatus.EXPIRED,
                s3_cleaned=exc.s3_cleaned,
                pinecone_cleaned=exc.pinecone_cleaned,
            )
