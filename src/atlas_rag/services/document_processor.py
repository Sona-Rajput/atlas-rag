"""Document validation, parsing, chunking, S3 upload, and Pinecone indexing."""

import io
import uuid
from datetime import UTC, datetime
from uuid import UUID

from pypdf import PdfReader

from atlas_rag.core.config import Settings
from atlas_rag.core.exceptions import (
    DocumentProcessingError,
    FileTooLargeError,
    S3ObjectNotFoundError,
    SessionExpiredError,
    SessionQuotaExceededError,
)
from atlas_rag.core.logging import get_logger
from atlas_rag.db.models import IngestionStatus, SessionDocumentRecord
from atlas_rag.db.repositories.document_repo import DocumentRepository
from atlas_rag.services.embedding_service import EmbeddingProvider
from atlas_rag.services.pinecone_store import PineconeVectorStore, VectorRecord
from atlas_rag.services.s3_storage import S3StorageService
from atlas_rag.services.session_service import SessionService
from atlas_rag.utils.chunking import TextChunk, chunk_text
from atlas_rag.utils.sanitization import sanitize_filename, validate_document_bytes
from atlas_rag.workers.cleanup_worker import SessionCleanupWorker

logger = get_logger(__name__)


class DocumentProcessorService:
    """Orchestrates session-isolated document upload, parsing, embedding, and retrieval."""

    def __init__(
        self,
        *,
        settings: Settings,
        session_service: SessionService,
        document_repo: DocumentRepository,
        s3_storage: S3StorageService,
        pinecone_store: PineconeVectorStore,
        embedding_provider: EmbeddingProvider,
        cleanup_worker: SessionCleanupWorker,
    ) -> None:
        self._settings = settings
        self._sessions = session_service
        self._docs = document_repo
        self._s3 = s3_storage
        self._pinecone = pinecone_store
        self._embeddings = embedding_provider
        self._cleanup = cleanup_worker

    def _extract_chunks(self, data: bytes, content_type: str) -> list[TextChunk]:
        """Parse document bytes into deterministic overlapping text chunks."""
        chunks: list[TextChunk] = []
        chunk_size = self._settings.chunk_size_chars
        overlap = self._settings.chunk_overlap_chars

        try:
            if content_type == "application/pdf":
                reader = PdfReader(io.BytesIO(data))
                next_idx = 0
                for page_num, page in enumerate(reader.pages, start=1):
                    text = page.extract_text() or ""
                    page_chunks = chunk_text(
                        text,
                        chunk_size=chunk_size,
                        chunk_overlap=overlap,
                        page_number=page_num,
                        start_index=next_idx,
                    )
                    chunks.extend(page_chunks)
                    next_idx += len(page_chunks)
            else:
                decoded = data.decode("utf-8")
                chunks = chunk_text(decoded, chunk_size=chunk_size, chunk_overlap=overlap)
        except Exception as exc:
            raise DocumentProcessingError(
                "Failed to parse document text.",
                cause=exc,
            ) from exc

        if not chunks:
            raise DocumentProcessingError("Document contains no extractable text.")
        return chunks

    async def upload_and_index(
        self,
        *,
        session_id: UUID,
        user_id: str,
        filename: str | None,
        content_type: str | None,
        data: bytes,
    ) -> tuple[SessionDocumentRecord, datetime]:
        """Validate, store in S3, embed, and upsert into the session's Pinecone namespace."""
        session = await self._sessions.validate_active_session(session_id, user_id)

        if len(data) == 0:
            raise DocumentProcessingError("Uploaded file is empty.")
        if len(data) > self._settings.max_upload_size_bytes:
            raise FileTooLargeError(
                f"File exceeds maximum size of {self._settings.max_upload_size_mb} MB.",
                context={"size_bytes": len(data)},
            )

        existing_count = await self._docs.count_for_session(session.session_id)
        if existing_count >= self._settings.max_docs_per_session:
            raise SessionQuotaExceededError(
                f"Session cannot exceed {self._settings.max_docs_per_session} documents."
            )

        safe_name = sanitize_filename(filename)
        canonical_mime = validate_document_bytes(safe_name, content_type, data)

        document_id = uuid.uuid4()
        s3_key = self._s3.build_document_key(session.session_id, document_id, safe_name)
        now = datetime.now(UTC)

        doc_record = await self._docs.create(
            SessionDocumentRecord(
                document_id=document_id,
                session_id=session.session_id,
                user_id=user_id,
                filename=safe_name,
                s3_key=s3_key,
                content_type=canonical_mime,
                size_bytes=len(data),
                chunk_count=0,
                ingestion_status=IngestionStatus.PROCESSING,
                created_at=now,
            )
        )

        try:
            await self._s3.upload_document(
                key=s3_key,
                data=data,
                content_type=canonical_mime,
                metadata={
                    "session_id": str(session.session_id),
                    "user_id": user_id,
                    "document_id": str(document_id),
                },
            )

            chunks = self._extract_chunks(data, canonical_mime)
            embeddings = await self._embeddings.embed_texts([c.text for c in chunks])
            if len(embeddings) != len(chunks):
                raise DocumentProcessingError("Embedding count mismatch with document chunks.")

            created_iso = now.isoformat()
            vectors = [
                VectorRecord(
                    id=f"{session.session_id}:{document_id}:{chunk.chunk_index:05d}",
                    values=embedding,
                    metadata={
                        "session_id": str(session.session_id),
                        "user_id": user_id,
                        "document_id": str(document_id),
                        "filename": safe_name,
                        "s3_key": s3_key,
                        "chunk_index": chunk.chunk_index,
                        "page_number": chunk.page_number or 0,
                        "text": chunk.text,
                        "created_at": created_iso,
                    },
                )
                for chunk, embedding in zip(chunks, embeddings, strict=True)
            ]

            await self._pinecone.upsert_vectors(session.pinecone_namespace, vectors)

            try:
                new_expires_at = await self._sessions.touch_active_session(session.session_id)
            except SessionExpiredError:
                await self._docs.mark_failed(document_id)
                await self._cleanup.process_due_session(session.session_id)
                raise

            await self._docs.mark_ready(document_id, chunk_count=len(vectors))
            doc_record.ingestion_status = IngestionStatus.READY
            doc_record.chunk_count = len(vectors)

            logger.info(
                "document_ingested",
                extra={
                    "session_id": str(session.session_id),
                    "user_id": user_id,
                    "document_id": str(document_id),
                    "chunk_count": len(vectors),
                    "size_bytes": len(data),
                },
            )
            return doc_record, new_expires_at
        except SessionExpiredError:
            raise
        except Exception:
            await self._docs.mark_failed(document_id)
            raise

    async def list_documents(
        self,
        *,
        session_id: UUID,
        user_id: str,
    ) -> list[SessionDocumentRecord]:
        """List all documents in the caller's active session."""
        await self._sessions.validate_active_session(session_id, user_id)
        await self._sessions.touch_active_session(session_id)
        return await self._docs.list_for_session(session_id, user_id)

    async def get_document_for_download(
        self,
        *,
        session_id: UUID,
        document_id: UUID,
        user_id: str,
    ) -> tuple[SessionDocumentRecord, bytes]:
        """Validate ownership and return document metadata + raw S3 bytes."""
        await self._sessions.validate_active_session(session_id, user_id)
        doc = await self._docs.get_for_session(session_id, document_id, user_id)
        if doc is None:
            raise S3ObjectNotFoundError(
                context={"session_id": str(session_id), "document_id": str(document_id)}
            )
        await self._sessions.touch_active_session(session_id)
        content = await self._s3.get_document_bytes(doc.s3_key)
        return doc, content

    async def get_document_presigned_url(
        self,
        *,
        session_id: UUID,
        document_id: UUID,
        user_id: str,
    ) -> tuple[SessionDocumentRecord, str]:
        """Validate ownership and return a short-lived presigned S3 download URL."""
        await self._sessions.validate_active_session(session_id, user_id)
        doc = await self._docs.get_for_session(session_id, document_id, user_id)
        if doc is None:
            raise S3ObjectNotFoundError(
                context={"session_id": str(session_id), "document_id": str(document_id)}
            )
        await self._sessions.touch_active_session(session_id)
        url = await self._s3.generate_presigned_download_url(doc.s3_key, doc.filename)
        return doc, url
