"""Unit tests for S3 storage, Pinecone vector store, SessionService, and CleanupWorker."""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from tests.conftest import FakePineconeIndex

from atlas_rag.core.config import Settings
from atlas_rag.core.exceptions import (
    PartialCleanupError,
    PineconeStoreError,
    S3StorageError,
    SessionExpiredError,
    SessionNotFoundError,
)
from atlas_rag.db.models import SessionStatus
from atlas_rag.db.repositories.session_repo import SessionRepository
from atlas_rag.services.pinecone_store import PineconeVectorStore, VectorRecord
from atlas_rag.services.s3_storage import S3StorageService
from atlas_rag.services.session_service import SessionService
from atlas_rag.workers.cleanup_worker import SessionCleanupWorker


async def test_s3_versioned_purge_handles_batches_and_delete_markers(
    test_settings: Settings,
    s3_client_with_versioning: Any,
) -> None:
    s3 = S3StorageService(test_settings, client=s3_client_with_versioning)
    session_id = uuid.uuid4()
    other_session_id = uuid.uuid4()
    prefix = s3.build_session_prefix(session_id)
    other_prefix = s3.build_session_prefix(other_session_id)

    # Create >1005 object versions (overwrites) to exercise pagination & 1000-key batching
    for idx in range(505):
        key = s3.build_document_key(session_id, uuid.uuid4(), f"file_{idx}.txt")
        await s3.upload_document(
            key=key,
            data=b"v1",
            content_type="text/plain",
            metadata={"session_id": str(session_id)},
        )
        await s3.upload_document(
            key=key,
            data=b"v2",
            content_type="text/plain",
            metadata={"session_id": str(session_id)},
        )

    other_key = s3.build_document_key(other_session_id, uuid.uuid4(), "keep.txt")
    await s3.upload_document(
        key=other_key,
        data=b"keep",
        content_type="text/plain",
        metadata={"session_id": str(other_session_id)},
    )

    deleted_count = await s3.purge_session_prefix(prefix)
    assert deleted_count == 1010
    assert await s3.list_session_keys(prefix) == []

    # Verify zero versions or delete markers remain
    versions_resp = s3_client_with_versioning.list_object_versions(
        Bucket=test_settings.s3_bucket_name,
        Prefix=prefix,
    )
    assert versions_resp.get("Versions", []) == []
    assert versions_resp.get("DeleteMarkers", []) == []

    # Other session objects must remain untouched
    assert await s3.list_session_keys(other_prefix) == [other_key]


async def test_s3_refuses_non_session_prefix(
    test_settings: Settings,
    s3_client_with_versioning: Any,
) -> None:
    s3 = S3StorageService(test_settings, client=s3_client_with_versioning)
    with pytest.raises(S3StorageError):
        await s3.purge_session_prefix("sessions/")
    with pytest.raises(S3StorageError):
        await s3.purge_session_prefix("")


async def test_pinecone_namespace_isolation_and_idempotent_purge(
    test_settings: Settings,
    fake_pinecone_index: FakePineconeIndex,
) -> None:
    store = PineconeVectorStore(test_settings, index=fake_pinecone_index)
    sess_a = uuid.uuid4()
    sess_b = uuid.uuid4()
    ns_a = store.build_namespace(sess_a)
    ns_b = store.build_namespace(sess_b)

    await store.upsert_vectors(
        ns_a,
        [
            VectorRecord(
                id="a1",
                values=[1.0, 0.0],
                metadata={"session_id": str(sess_a), "user_id": "u1", "text": "alpha"},
            )
        ],
    )
    await store.upsert_vectors(
        ns_b,
        [
            VectorRecord(
                id="b1",
                values=[1.0, 0.0],
                metadata={"session_id": str(sess_b), "user_id": "u2", "text": "beta"},
            )
        ],
    )

    matches_a = await store.query_session(
        namespace=ns_a,
        vector=[1.0, 0.0],
        session_id=sess_a,
        user_id="u1",
    )
    assert [m.id for m in matches_a] == ["a1"]

    # Purge with eventual stats lag still succeeds once stats converge to 0
    fake_pinecone_index.eventual_stats_lag_calls = 2
    await store.purge_namespace(ns_a)
    assert ns_a not in fake_pinecone_index.namespaces
    assert ns_b in fake_pinecone_index.namespaces

    # Idempotent repeat delete even when index throws 404
    fake_pinecone_index.delete_404_on_missing = True
    await store.purge_namespace(ns_a)

    with pytest.raises(PineconeStoreError):
        await store.purge_namespace("invalid_ns")


async def test_session_service_ownership_and_expiration(
    test_settings: Settings,
    db_engine_and_sessionmaker: Any,
) -> None:
    _, session_factory = db_engine_and_sessionmaker
    async with session_factory() as db:
        repo = SessionRepository(db)
        svc = SessionService(repo, test_settings)

        session = await svc.create_session("user-a")
        assert session.status == SessionStatus.ACTIVE
        assert session.s3_prefix == f"sessions/{session.session_id}/"
        assert session.pinecone_namespace == f"sess_{session.session_id}"

        with pytest.raises(SessionNotFoundError):
            await svc.validate_active_session(session.session_id, "user-b")

        # Simulate expiration > 30m
        session.expires_at = datetime.now(UTC) - timedelta(seconds=1)
        await db.commit()

        with pytest.raises(SessionExpiredError):
            await svc.validate_active_session(session.session_id, "user-a")

        updated = await repo.get_by_id(session.session_id)
        assert updated is not None
        assert updated.status == SessionStatus.EXPIRED


async def test_cleanup_worker_partial_failure_recovery_and_max_attempts(
    test_settings: Settings,
    db_engine_and_sessionmaker: Any,
    s3_client_with_versioning: Any,
    fake_pinecone_index: FakePineconeIndex,
) -> None:
    _, session_factory = db_engine_and_sessionmaker
    s3 = S3StorageService(test_settings, client=s3_client_with_versioning)
    pinecone = PineconeVectorStore(test_settings, index=fake_pinecone_index)

    async with session_factory() as db:
        repo = SessionRepository(db)
        svc = SessionService(repo, test_settings)
        worker = SessionCleanupWorker(
            session_repo=repo,
            s3_storage=s3,
            pinecone_store=pinecone,
            settings=test_settings,
        )

        sess = await svc.create_session("user-partial")
        key = s3.build_document_key(sess.session_id, uuid.uuid4(), "doc.txt")
        await s3.upload_document(key=key, data=b"hello", content_type="text/plain", metadata={})
        await pinecone.upsert_vectors(
            sess.pinecone_namespace,
            [
                VectorRecord(
                    id="v1",
                    values=[1.0, 0.0],
                    metadata={"session_id": str(sess.session_id), "user_id": "user-partial"},
                )
            ],
        )

        # Force idle expiration
        sess.expires_at = datetime.now(UTC) - timedelta(minutes=1)
        await db.commit()

        # First run: S3 succeeds, Pinecone fails across all retry_sync attempts
        fake_pinecone_index.fail_delete_count = 3
        with pytest.raises(PartialCleanupError) as exc_info:
            await worker.process_due_session(sess.session_id)
        assert exc_info.value.s3_cleaned is True
        assert exc_info.value.pinecone_cleaned is False

        mid_state = await repo.get_by_id(sess.session_id)
        assert mid_state is not None
        assert mid_state.s3_cleaned_at is not None
        assert mid_state.pinecone_cleaned_at is None
        assert mid_state.status == SessionStatus.EXPIRED

        # Second run: S3 skipped, Pinecone succeeds -> CLEANED_UP
        results = await worker.run_due_cleanups()
        assert len(results) == 1
        assert results[0].status == SessionStatus.CLEANED_UP

        # Test permanent failure after max_attempts (3)
        sess2 = await svc.create_session("user-fail")
        sess2.expires_at = datetime.now(UTC) - timedelta(minutes=1)
        await db.commit()

        for _ in range(test_settings.cleanup_max_attempts):
            fake_pinecone_index.fail_delete_count = 3
            await worker.run_due_cleanups()

        failed_state = await repo.get_by_id(sess2.session_id)
        assert failed_state is not None
        assert failed_state.status == SessionStatus.CLEANUP_FAILED
        assert failed_state.cleanup_attempts == test_settings.cleanup_max_attempts
