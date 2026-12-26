"""Integration tests for FastAPI session isolation, RAG, and cleanup endpoints."""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from tests.conftest import FakePineconeIndex, make_jwt_token

from atlas_rag.core.config import Settings
from atlas_rag.db.models import SessionStatus
from atlas_rag.db.repositories.session_repo import SessionRepository
from atlas_rag.services.pinecone_store import PineconeVectorStore
from atlas_rag.services.s3_storage import S3StorageService
from atlas_rag.workers.scheduler import run_cleanup_sweep


async def test_session_lifecycle_and_idempotent_end_session(
    api_client: AsyncClient,
) -> None:
    assert (await api_client.get("/health/live")).status_code == 200
    assert (await api_client.get("/health/ready")).status_code == 200

    headers = {"Authorization": f"Bearer {make_jwt_token('alice')}"}

    create_resp = await api_client.post("/api/v1/sessions", headers=headers)
    assert create_resp.status_code == 201
    created = create_resp.json()
    session_id = created["session_id"]
    assert created["status"] == "ACTIVE"
    assert created["ttl_seconds"] == 1800

    status_resp = await api_client.get(f"/api/v1/sessions/{session_id}", headers=headers)
    assert status_resp.status_code == 200
    assert status_resp.json()["status"] == "ACTIVE"

    hb_resp = await api_client.post(f"/api/v1/sessions/{session_id}/heartbeat", headers=headers)
    assert hb_resp.status_code == 200

    del_resp_1 = await api_client.delete(f"/api/v1/sessions/{session_id}", headers=headers)
    assert del_resp_1.status_code == 200
    assert del_resp_1.json()["status"] == "CLEANED_UP"
    assert del_resp_1.json()["s3_cleaned"] is True
    assert del_resp_1.json()["pinecone_cleaned"] is True

    # Idempotent repeat End Session
    del_resp_2 = await api_client.delete(f"/api/v1/sessions/{session_id}", headers=headers)
    assert del_resp_2.status_code == 200
    assert del_resp_2.json()["status"] == "CLEANED_UP"

    # Ended session rejects query with 410 Gone
    query_resp = await api_client.post(
        f"/api/v1/sessions/{session_id}/query",
        headers=headers,
        json={"query": "anything", "top_k": 3},
    )
    assert query_resp.status_code == 410
    assert query_resp.json()["error_code"] == "SESSION_EXPIRED"


async def test_cross_user_isolation_and_auth_guards(api_client: AsyncClient) -> None:
    alice_headers = {"Authorization": f"Bearer {make_jwt_token('alice')}"}
    bob_headers = {"Authorization": f"Bearer {make_jwt_token('bob')}"}
    expired_headers = {"Authorization": f"Bearer {make_jwt_token('alice', expired=True)}"}

    # Unauthenticated / expired token rejected
    assert (await api_client.post("/api/v1/sessions")).status_code == 401
    assert (await api_client.post("/api/v1/sessions", headers=expired_headers)).status_code == 401

    # Alice creates session and uploads document
    create_res = await api_client.post("/api/v1/sessions", headers=alice_headers)
    sess_id = create_res.json()["session_id"]
    upload_resp = await api_client.post(
        f"/api/v1/sessions/{sess_id}/documents",
        headers=alice_headers,
        files={"file": ("secret.txt", b"Alice confidential notes", "text/plain")},
    )
    assert upload_resp.status_code == 201
    doc_id = upload_resp.json()["document_id"]

    # Bob is denied across every endpoint with 404 (no existence leakage)
    get_res = await api_client.get(f"/api/v1/sessions/{sess_id}", headers=bob_headers)
    assert get_res.status_code == 404
    assert (
        await api_client.post(
            f"/api/v1/sessions/{sess_id}/documents",
            headers=bob_headers,
            files={"file": ("x.txt", b"hack", "text/plain")},
        )
    ).status_code == 404
    assert (
        await api_client.get(f"/api/v1/sessions/{sess_id}/documents", headers=bob_headers)
    ).status_code == 404
    assert (
        await api_client.get(f"/api/v1/sessions/{sess_id}/documents/{doc_id}", headers=bob_headers)
    ).status_code == 404
    assert (
        await api_client.post(
            f"/api/v1/sessions/{sess_id}/query",
            headers=bob_headers,
            json={"query": "confidential", "top_k": 5},
        )
    ).status_code == 404
    assert (
        await api_client.delete(f"/api/v1/sessions/{sess_id}", headers=bob_headers)
    ).status_code == 404

    # Client-forged arbitrary session_id fails
    forged_id = str(uuid.uuid4())
    assert (
        await api_client.get(f"/api/v1/sessions/{forged_id}", headers=alice_headers)
    ).status_code == 404


async def test_document_upload_query_download_and_complete_purge(
    api_client: AsyncClient,
    test_settings: Settings,
    s3_client_with_versioning: Any,
    fake_pinecone_index: FakePineconeIndex,
) -> None:
    alice_headers = {"Authorization": f"Bearer {make_jwt_token('alice')}"}
    sess_1 = (await api_client.post("/api/v1/sessions", headers=alice_headers)).json()["session_id"]
    sess_2 = (await api_client.post("/api/v1/sessions", headers=alice_headers)).json()["session_id"]

    up_1 = await api_client.post(
        f"/api/v1/sessions/{sess_1}/documents",
        headers=alice_headers,
        files={
            "file": (
                "../../evil/guide.md",
                b"# Guide\nS3 prefix isolation rule.",
                "text/markdown",
            )
        },
    )
    assert up_1.status_code == 201
    doc_1 = up_1.json()
    assert doc_1["filename"] == "guide.md"
    assert doc_1["chunk_count"] == 1

    up_2 = await api_client.post(
        f"/api/v1/sessions/{sess_2}/documents",
        headers=alice_headers,
        files={"file": ("other.txt", b"Unrelated second session content.", "text/plain")},
    )
    assert up_2.status_code == 201

    # List & stream download from Session 1
    list_resp = await api_client.get(f"/api/v1/sessions/{sess_1}/documents", headers=alice_headers)
    assert list_resp.status_code == 200
    assert len(list_resp.json()["documents"]) == 1

    dl_resp = await api_client.get(
        f"/api/v1/sessions/{sess_1}/documents/{doc_1['document_id']}",
        headers=alice_headers,
    )
    assert dl_resp.status_code == 200
    assert dl_resp.content == b"# Guide\nS3 prefix isolation rule."

    presigned_resp = await api_client.get(
        f"/api/v1/sessions/{sess_1}/documents/{doc_1['document_id']}?presigned=true",
        headers=alice_headers,
    )
    assert presigned_resp.status_code == 200
    assert "download_url" in presigned_resp.json()

    # Query Session 1 returns only Session 1 citation
    q_resp = await api_client.post(
        f"/api/v1/sessions/{sess_1}/query",
        headers=alice_headers,
        json={"query": "S3 prefix isolation", "top_k": 5},
    )
    assert q_resp.status_code == 200
    citations = q_resp.json()["citations"]
    assert len(citations) == 1
    assert citations[0]["document_id"] == doc_1["document_id"]

    # End Session 1 and verify S3 versions & Pinecone namespace purged, Session 2 intact
    del_resp = await api_client.delete(f"/api/v1/sessions/{sess_1}", headers=alice_headers)
    assert del_resp.status_code == 200

    versions = s3_client_with_versioning.list_object_versions(
        Bucket=test_settings.s3_bucket_name,
        Prefix=f"sessions/{sess_1}/",
    )
    assert versions.get("Versions", []) == []
    assert versions.get("DeleteMarkers", []) == []
    assert f"sess_{sess_1}" not in fake_pinecone_index.namespaces
    assert f"sess_{sess_2}" in fake_pinecone_index.namespaces


async def test_partial_delete_recovery_and_scheduled_expiration_sweep(
    api_client: AsyncClient,
    test_settings: Settings,
    db_engine_and_sessionmaker: tuple[Any, async_sessionmaker[AsyncSession]],
    s3_client_with_versioning: Any,
    fake_pinecone_index: FakePineconeIndex,
) -> None:
    _, session_factory = db_engine_and_sessionmaker
    headers = {"Authorization": f"Bearer {make_jwt_token('charlie')}"}

    sess_id = (await api_client.post("/api/v1/sessions", headers=headers)).json()["session_id"]
    await api_client.post(
        f"/api/v1/sessions/{sess_id}/documents",
        headers=headers,
        files={"file": ("notes.txt", b"Cleanup resilience check.", "text/plain")},
    )

    # Simulate Pinecone outage during End Session (exceeds per-call retry_sync attempts)
    fake_pinecone_index.fail_delete_count = 3
    del_resp = await api_client.delete(f"/api/v1/sessions/{sess_id}", headers=headers)
    assert del_resp.status_code == 202
    assert del_resp.json()["s3_cleaned"] is True
    assert del_resp.json()["pinecone_cleaned"] is False

    # Scheduled sweep finishes Pinecone cleanup
    s3_svc = S3StorageService(test_settings, client=s3_client_with_versioning)
    pc_svc = PineconeVectorStore(test_settings, index=fake_pinecone_index)
    cleaned = await run_cleanup_sweep(
        session_factory,
        test_settings,
        s3_storage=s3_svc,
        pinecone_store=pc_svc,
    )
    assert cleaned == 1

    # Also test automatic 30-minute inactivity expiration sweep
    idle_sess = (await api_client.post("/api/v1/sessions", headers=headers)).json()["session_id"]
    await api_client.post(
        f"/api/v1/sessions/{idle_sess}/documents",
        headers=headers,
        files={"file": ("idle.txt", b"Idle session document.", "text/plain")},
    )
    async with session_factory() as db:
        repo = SessionRepository(db)
        rec = await repo.get_by_id(uuid.UUID(idle_sess))
        assert rec is not None
        rec.expires_at = datetime.now(UTC) - timedelta(minutes=31)
        await db.commit()

    cleaned_idle = await run_cleanup_sweep(
        session_factory,
        test_settings,
        s3_storage=s3_svc,
        pinecone_store=pc_svc,
    )
    assert cleaned_idle == 1

    async with session_factory() as db:
        repo = SessionRepository(db)
        final_rec = await repo.get_by_id(uuid.UUID(idle_sess))
        assert final_rec is not None
        assert final_rec.status == SessionStatus.CLEANED_UP
