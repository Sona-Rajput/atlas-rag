"""Embedding provider protocol and OpenAI-compatible async client."""

from collections.abc import Sequence
from typing import Protocol

import httpx

from atlas_rag.core.config import Settings
from atlas_rag.core.exceptions import EmbeddingError
from atlas_rag.utils.chunking import chunked
from atlas_rag.utils.retry import retry_async


class EmbeddingProvider(Protocol):
    """Protocol for generating dense vector embeddings from text chunks."""

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...


def _is_retryable_http_error(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {429, 500, 502, 503, 504}
    return isinstance(exc, httpx.TransportError)


class OpenAICompatibleEmbeddingProvider:
    """Async OpenAI-compatible embeddings API client."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._http_client = http_client

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 64,
    ) -> list[list[float]]:
        """Generate embedding vectors for a sequence of texts in bounded batches."""
        if not texts:
            return []

        api_key = self._settings.llm_api_key.get_secret_value()
        if not api_key:
            raise EmbeddingError("LLM_API_KEY is not configured for embeddings.")

        url = f"{self._settings.llm_base_url.rstrip('/')}/embeddings"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        all_vectors: list[list[float]] = []
        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(timeout=30.0)
        try:
            for batch in chunked(texts, batch_size):

                async def _call(input_batch: Sequence[str] = batch) -> list[list[float]]:
                    resp = await client.post(
                        url,
                        headers=headers,
                        json={
                            "model": self._settings.embedding_model,
                            "input": list(input_batch),
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json().get("data", [])
                    ordered = sorted(data, key=lambda item: int(item["index"]))
                    return [list(map(float, item["embedding"])) for item in ordered]

                batch_vectors = await retry_async(
                    _call,
                    retry_on=(httpx.HTTPStatusError, httpx.TransportError),
                    should_retry=_is_retryable_http_error,
                )
                all_vectors.extend(batch_vectors)
            return all_vectors
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("Embedding generation failed.", cause=exc) from exc
        finally:
            if owns_client:
                await client.aclose()
