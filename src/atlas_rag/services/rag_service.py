"""Session-scoped RAG retrieval and LLM response orchestration."""

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol
from uuid import UUID

import httpx

from atlas_rag.core.config import Settings
from atlas_rag.core.exceptions import LLMGenerationError
from atlas_rag.core.logging import get_logger
from atlas_rag.services.embedding_service import EmbeddingProvider
from atlas_rag.services.pinecone_store import PineconeVectorStore
from atlas_rag.services.session_service import SessionService
from atlas_rag.utils.retry import retry_async

logger = get_logger(__name__)


class LLMProvider(Protocol):
    """Protocol for generating an answer given a system prompt and user context."""

    async def generate(self, *, system_prompt: str, user_prompt: str) -> str: ...


@dataclass(frozen=True, slots=True)
class Citation:
    """Source document chunk citation returned alongside a RAG response."""

    document_id: str
    filename: str
    chunk_index: int
    score: float


@dataclass(frozen=True, slots=True)
class RagQueryResult:
    """Structured output of a session-scoped RAG query."""

    session_id: UUID
    answer: str
    citations: list[Citation]
    expires_at: datetime


def _is_retryable_http_error(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {429, 500, 502, 503, 504}
    return isinstance(exc, httpx.TransportError)


class OpenAICompatibleLLMProvider:
    """Async OpenAI-compatible chat completions client."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._http_client = http_client

    async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        """Generate an assistant response from chat completions endpoint."""
        api_key = self._settings.llm_api_key.get_secret_value()
        if not api_key:
            raise LLMGenerationError("LLM_API_KEY is not configured for generation.")

        url = f"{self._settings.llm_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(timeout=60.0)
        try:

            async def _call() -> str:
                resp = await client.post(
                    url,
                    headers=headers,
                    json={
                        "model": self._settings.llm_model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 0.1,
                    },
                )
                resp.raise_for_status()
                choices = resp.json().get("choices", [])
                if not choices:
                    raise LLMGenerationError("LLM provider returned no choices.")
                content = choices[0].get("message", {}).get("content")
                if not isinstance(content, str):
                    raise LLMGenerationError("LLM provider returned empty content.")
                return content

            return await retry_async(
                _call,
                retry_on=(httpx.HTTPStatusError, httpx.TransportError),
                should_retry=_is_retryable_http_error,
            )
        except LLMGenerationError:
            raise
        except Exception as exc:
            raise LLMGenerationError("LLM generation failed.", cause=exc) from exc
        finally:
            if owns_client:
                await client.aclose()


class RagService:
    """Executes retrieval strictly within the caller's active session namespace."""

    def __init__(
        self,
        *,
        session_service: SessionService,
        embedding_provider: EmbeddingProvider,
        pinecone_store: PineconeVectorStore,
        llm_provider: LLMProvider,
    ) -> None:
        self._sessions = session_service
        self._embeddings = embedding_provider
        self._pinecone = pinecone_store
        self._llm = llm_provider

    async def query(
        self,
        *,
        session_id: UUID,
        user_id: str,
        query_text: str,
        top_k: int = 5,
    ) -> RagQueryResult:
        """Validate session, search its dedicated namespace, and synthesize response."""
        session = await self._sessions.validate_active_session(session_id, user_id)
        new_expires_at = await self._sessions.touch_active_session(session.session_id)

        query_vectors = await self._embeddings.embed_texts([query_text])
        if not query_vectors:
            raise LLMGenerationError("Query embedding returned empty vector.")

        matches = await self._pinecone.query_session(
            namespace=session.pinecone_namespace,
            vector=query_vectors[0],
            session_id=session.session_id,
            user_id=user_id,
            top_k=top_k,
        )

        context_blocks: list[str] = []
        citations: list[Citation] = []
        for match in matches:
            text = str(match.metadata.get("text", "")).strip()
            filename = str(match.metadata.get("filename", "unknown"))
            document_id = str(match.metadata.get("document_id", ""))
            chunk_index = int(match.metadata.get("chunk_index", 0))
            if text:
                context_blocks.append(f"[{filename} | chunk {chunk_index}]\n{text}")
            citations.append(
                Citation(
                    document_id=document_id,
                    filename=filename,
                    chunk_index=chunk_index,
                    score=match.score,
                )
            )

        if not context_blocks:
            return RagQueryResult(
                session_id=session.session_id,
                answer="No relevant content was found in this session's uploaded documents.",
                citations=[],
                expires_at=new_expires_at,
            )

        system_prompt = (
            "You are a helpful assistant answering strictly from the provided session "
            "document excerpts. If the excerpts do not contain the answer, state that clearly."
        )
        context_joined = "\n\n---\n\n".join(context_blocks)
        user_prompt = f"Context:\n{context_joined}\n\nQuestion: {query_text}"
        answer = await self._llm.generate(system_prompt=system_prompt, user_prompt=user_prompt)

        logger.info(
            "session_rag_query_completed",
            extra={
                "session_id": str(session.session_id),
                "user_id": user_id,
                "match_count": len(citations),
            },
        )
        return RagQueryResult(
            session_id=session.session_id,
            answer=answer,
            citations=citations,
            expires_at=new_expires_at,
        )
