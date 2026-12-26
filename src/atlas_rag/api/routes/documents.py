"""Session-isolated document upload, listing, and download endpoints."""

from uuid import UUID

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile, status

from atlas_rag.api.dependencies import (
    get_app_settings,
    get_current_user,
    get_document_processor,
)
from atlas_rag.api.schemas.document import (
    DocumentListResponse,
    DocumentSummary,
    DocumentUploadResponse,
    PresignedDownloadResponse,
)
from atlas_rag.core.config import Settings
from atlas_rag.core.context import log_context
from atlas_rag.core.security import AuthUser
from atlas_rag.services.document_processor import DocumentProcessorService

router = APIRouter(prefix="/api/v1/sessions/{session_id}/documents", tags=["documents"])


@router.post("", status_code=status.HTTP_201_CREATED, response_model=DocumentUploadResponse)
async def upload_document(
    session_id: UUID,
    file: UploadFile = File(...),
    current_user: AuthUser = Depends(get_current_user),
    processor: DocumentProcessorService = Depends(get_document_processor),
) -> DocumentUploadResponse:
    """Upload a document to S3 and index its embeddings in the session namespace."""
    with log_context(session_id=str(session_id), user_id=current_user.user_id):
        data = await file.read()
        doc, expires_at = await processor.upload_and_index(
            session_id=session_id,
            user_id=current_user.user_id,
            filename=file.filename,
            content_type=file.content_type,
            data=data,
        )
        return DocumentUploadResponse(
            document_id=doc.document_id,
            session_id=doc.session_id,
            filename=doc.filename,
            size_bytes=doc.size_bytes,
            chunk_count=doc.chunk_count,
            ingestion_status=doc.ingestion_status,
            expires_at=expires_at,
        )


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    session_id: UUID,
    current_user: AuthUser = Depends(get_current_user),
    processor: DocumentProcessorService = Depends(get_document_processor),
) -> DocumentListResponse:
    """List documents stored in an active owned session."""
    with log_context(session_id=str(session_id), user_id=current_user.user_id):
        docs = await processor.list_documents(
            session_id=session_id,
            user_id=current_user.user_id,
        )
        return DocumentListResponse(
            session_id=session_id,
            documents=[
                DocumentSummary(
                    document_id=d.document_id,
                    filename=d.filename,
                    content_type=d.content_type,
                    size_bytes=d.size_bytes,
                    chunk_count=d.chunk_count,
                    ingestion_status=d.ingestion_status,
                    created_at=d.created_at,
                )
                for d in docs
            ],
        )


@router.get("/{document_id}")
async def retrieve_document(
    session_id: UUID,
    document_id: UUID,
    presigned: bool = Query(default=False),
    current_user: AuthUser = Depends(get_current_user),
    processor: DocumentProcessorService = Depends(get_document_processor),
    settings: Settings = Depends(get_app_settings),
) -> Response:
    """Stream document bytes from S3 or issue a short-lived presigned download URL."""
    with log_context(
        session_id=str(session_id),
        user_id=current_user.user_id,
        document_id=str(document_id),
    ):
        if presigned:
            doc, url = await processor.get_document_presigned_url(
                session_id=session_id,
                document_id=document_id,
                user_id=current_user.user_id,
            )
            payload = PresignedDownloadResponse(
                document_id=doc.document_id,
                session_id=doc.session_id,
                filename=doc.filename,
                download_url=url,
                expires_in_seconds=settings.s3_presigned_url_ttl_seconds,
            )
            return Response(
                content=payload.model_dump_json(),
                media_type="application/json",
            )

        doc, content = await processor.get_document_for_download(
            session_id=session_id,
            document_id=document_id,
            user_id=current_user.user_id,
        )
        return Response(
            content=content,
            media_type=doc.content_type,
            headers={"Content-Disposition": f'attachment; filename="{doc.filename}"'},
        )
