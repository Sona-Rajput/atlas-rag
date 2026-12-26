"""Session-scoped RAG query endpoint."""

from uuid import UUID

from fastapi import APIRouter, Depends

from atlas_rag.api.dependencies import get_current_user, get_rag_service
from atlas_rag.api.schemas.query import CitationItem, QueryRequest, QueryResponse
from atlas_rag.core.context import log_context
from atlas_rag.core.security import AuthUser
from atlas_rag.services.rag_service import RagService

router = APIRouter(prefix="/api/v1/sessions/{session_id}/query", tags=["query"])


@router.post("", response_model=QueryResponse)
async def query_session(
    session_id: UUID,
    body: QueryRequest,
    current_user: AuthUser = Depends(get_current_user),
    rag_service: RagService = Depends(get_rag_service),
) -> QueryResponse:
    """Perform similarity search within the session's Pinecone namespace and generate answer."""
    with log_context(session_id=str(session_id), user_id=current_user.user_id):
        result = await rag_service.query(
            session_id=session_id,
            user_id=current_user.user_id,
            query_text=body.query,
            top_k=body.top_k,
        )
        return QueryResponse(
            session_id=result.session_id,
            answer=result.answer,
            citations=[
                CitationItem(
                    document_id=c.document_id,
                    filename=c.filename,
                    chunk_index=c.chunk_index,
                    score=c.score,
                )
                for c in result.citations
            ],
            expires_at=result.expires_at,
        )
