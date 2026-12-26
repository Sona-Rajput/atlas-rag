"""Unit tests for OpenAI-compatible HTTP providers, PDF parsing, presigned URLs, and health."""

import io
import json
import uuid
from typing import Any

import httpx
import pytest
from pypdf import PdfWriter
from tests.conftest import FakeEmbeddingProvider, FakePineconeIndex

from atlas_rag.core.config import Settings
from atlas_rag.core.exceptions import (
    DocumentProcessingError,
    EmbeddingError,
    FileTooLargeError,
    LLMGenerationError,
    SessionQuotaExceededError,
)
from atlas_rag.db.repositories.document_repo import DocumentRepository
from atlas_rag.db.repositories.session_repo import SessionRepository
from atlas_rag.services.document_processor import DocumentProcessorService
from atlas_rag.services.embedding_service import OpenAICompatibleEmbeddingProvider
from atlas_rag.services.pinecone_store import PineconeVectorStore
from atlas_rag.services.rag_service import OpenAICompatibleLLMProvider
from atlas_rag.services.s3_storage import S3StorageService
from atlas_rag.services.session_service import SessionService
from atlas_rag.workers.cleanup_worker import SessionCleanupWorker


def _make_minimal_pdf_bytes() -> bytes:
    """Create a valid minimal PDF (with stream placeholder) or mock PdfReader target."""
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


async def test_openai_compatible_embedding_provider_retries_and_orders(
    test_settings: Settings,
) -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(429, json={"error": "rate limit"})
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == test_settings.embedding_model
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.2, 0.3]},
                    {"index": 0, "embedding": [0.1, 0.4]},
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleEmbeddingProvider(test_settings, http_client=client)
        vectors = await provider.embed_texts(["first", "second"])

    assert calls["count"] == 2
    assert vectors == [[0.1, 0.4], [0.2, 0.3]]
    assert await provider.embed_texts([]) == []


async def test_openai_compatible_embedding_and_llm_error_wrapping(
    test_settings: Settings,
) -> None:
    def fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "bad request"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_handler)) as client:
        emb = OpenAICompatibleEmbeddingProvider(test_settings, http_client=client)
        with pytest.raises(EmbeddingError):
            await emb.embed_texts(["hello"])

        llm = OpenAICompatibleLLMProvider(test_settings, http_client=client)
        with pytest.raises(LLMGenerationError):
            await llm.generate(system_prompt="sys", user_prompt="usr")


async def test_openai_compatible_llm_provider_success(test_settings: Settings) -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Verified answer."}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as client:
        llm = OpenAICompatibleLLMProvider(test_settings, http_client=client)
        answer = await llm.generate(system_prompt="sys", user_prompt="usr")
    assert answer == "Verified answer."


async def test_document_processor_limits_presigned_and_empty_pdf(
    test_settings: Settings,
    db_engine_and_sessionmaker: Any,
    s3_client_with_versioning: Any,
    fake_pinecone_index: FakePineconeIndex,
) -> None:
    _, session_factory = db_engine_and_sessionmaker
    s3 = S3StorageService(test_settings, client=s3_client_with_versioning)
    pinecone = PineconeVectorStore(test_settings, index=fake_pinecone_index)

    async with session_factory() as db:
        sess_repo = SessionRepository(db)
        doc_repo = DocumentRepository(db)
        sess_svc = SessionService(sess_repo, test_settings)
        worker = SessionCleanupWorker(
            session_repo=sess_repo,
            s3_storage=s3,
            pinecone_store=pinecone,
            settings=test_settings,
        )
        processor = DocumentProcessorService(
            settings=test_settings,
            session_service=sess_svc,
            document_repo=doc_repo,
            s3_storage=s3,
            pinecone_store=pinecone,
            embedding_provider=FakeEmbeddingProvider(),
            cleanup_worker=worker,
        )

        sess = await sess_svc.create_session("u-doc")

        # Empty upload rejected
        with pytest.raises(DocumentProcessingError):
            await processor.upload_and_index(
                session_id=sess.session_id,
                user_id="u-doc",
                filename="empty.txt",
                content_type="text/plain",
                data=b"",
            )

        # Oversized upload rejected
        oversized = b"x" * (test_settings.max_upload_size_bytes + 1)
        with pytest.raises(FileTooLargeError):
            await processor.upload_and_index(
                session_id=sess.session_id,
                user_id="u-doc",
                filename="huge.txt",
                content_type="text/plain",
                data=oversized,
            )

        # Blank PDF rejected as unextractable
        with pytest.raises(DocumentProcessingError):
            await processor.upload_and_index(
                session_id=sess.session_id,
                user_id="u-doc",
                filename="blank.pdf",
                content_type="application/pdf",
                data=_make_minimal_pdf_bytes(),
            )

        # Valid upload + presigned URL generation
        doc, _ = await processor.upload_and_index(
            session_id=sess.session_id,
            user_id="u-doc",
            filename="valid.txt",
            content_type="text/plain",
            data=b"Session isolated document content.",
        )
        _, presigned_url = await processor.get_document_presigned_url(
            session_id=sess.session_id,
            document_id=doc.document_id,
            user_id="u-doc",
        )
        assert test_settings.s3_bucket_name in presigned_url

        # Quota limit enforced
        test_settings.max_docs_per_session = 1
        with pytest.raises(SessionQuotaExceededError):
            await processor.upload_and_index(
                session_id=sess.session_id,
                user_id="u-doc",
                filename="second.txt",
                content_type="text/plain",
                data=b"Over quota",
            )
        assert uuid.UUID(str(doc.document_id)) == doc.document_id
