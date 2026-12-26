"""Session-isolated Pinecone vector storage service."""

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Protocol
from uuid import UUID

from pinecone import Pinecone

from atlas_rag.core.config import Settings
from atlas_rag.core.exceptions import PineconeStoreError
from atlas_rag.core.logging import get_logger
from atlas_rag.utils.chunking import chunked
from atlas_rag.utils.retry import retry_sync

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class VectorRecord:
    """A single embedding vector and metadata payload for Pinecone upsert."""

    id: str
    values: list[float]
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class VectorMatch:
    """A similarity search result returned from Pinecone."""

    id: str
    score: float
    metadata: dict[str, Any]


class PineconeIndexProtocol(Protocol):
    """Minimal typed interface satisfied by Pinecone Index and test doubles."""

    def upsert(self, *, vectors: list[dict[str, Any]], namespace: str) -> Any: ...

    def query(
        self,
        *,
        namespace: str,
        vector: list[float],
        top_k: int,
        include_metadata: bool,
        filter: dict[str, Any],
    ) -> Any: ...

    def delete(self, *, delete_all: bool, namespace: str) -> Any: ...

    def describe_index_stats(self) -> Any: ...


def _is_not_found_error(exc: BaseException) -> bool:
    status = getattr(exc, "status", None)
    if status == 404:
        return True
    msg = str(exc).lower()
    return "namespace not found" in msg or "status_code=404" in msg or "(404)" in msg


def _is_retryable_pinecone_error(exc: BaseException) -> bool:
    if _is_not_found_error(exc):
        return False
    status = getattr(exc, "status", None)
    if isinstance(status, int):
        return status in {429, 500, 502, 503, 504}
    return True


def _extract_attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class PineconeVectorStore:
    """Manages session-scoped Pinecone namespaces, upserts, queries, and cleanup."""

    def __init__(
        self,
        settings: Settings,
        index: PineconeIndexProtocol | None = None,
    ) -> None:
        self._settings = settings
        self._index_override = index

    @staticmethod
    def build_namespace(session_id: UUID) -> str:
        """Return deterministic Pinecone namespace for a session."""
        return f"sess_{session_id}"

    def _get_index(self) -> PineconeIndexProtocol:
        if self._index_override is not None:
            return self._index_override
        api_key = self._settings.pinecone_api_key.get_secret_value()
        if not api_key:
            raise PineconeStoreError("PINECONE_API_KEY is not configured.")
        client = Pinecone(api_key=api_key)
        index: PineconeIndexProtocol = client.Index(self._settings.pinecone_index_name)
        self._index_override = index
        return index

    async def upsert_vectors(
        self,
        namespace: str,
        vectors: Sequence[VectorRecord],
        *,
        batch_size: int = 100,
    ) -> int:
        """Batch upsert embeddings into the dedicated session namespace."""
        if not vectors:
            return 0

        index = self._get_index()

        def _upsert_all() -> int:
            count = 0
            for batch in chunked(vectors, batch_size):
                payload = [
                    {"id": v.id, "values": v.values, "metadata": v.metadata}
                    for v in batch
                ]
                retry_sync(
                    partial(index.upsert, vectors=payload, namespace=namespace),
                    should_retry=_is_retryable_pinecone_error,
                )
                count += len(payload)
            return count

        try:
            upserted = await asyncio.to_thread(_upsert_all)
            logger.info(
                "pinecone_vectors_upserted",
                extra={"pinecone_namespace": namespace, "vector_count": upserted},
            )
            return upserted
        except PineconeStoreError:
            raise
        except Exception as exc:
            raise PineconeStoreError(
                "Failed to upsert vectors into Pinecone.",
                cause=exc,
                context={"pinecone_namespace": namespace},
            ) from exc

    async def query_session(
        self,
        *,
        namespace: str,
        vector: list[float],
        session_id: UUID,
        user_id: str,
        top_k: int = 5,
    ) -> list[VectorMatch]:
        """Run similarity search strictly within the session namespace and owner filter."""
        index = self._get_index()
        bounded_top_k = max(1, min(top_k, 20))
        metadata_filter: dict[str, Any] = {
            "session_id": {"$eq": str(session_id)},
            "user_id": {"$eq": user_id},
        }

        def _query() -> list[VectorMatch]:
            response = retry_sync(
                lambda: index.query(
                    namespace=namespace,
                    vector=vector,
                    top_k=bounded_top_k,
                    include_metadata=True,
                    filter=metadata_filter,
                ),
                should_retry=_is_retryable_pinecone_error,
            )
            raw_matches = _extract_attr(response, "matches", []) or []
            matches: list[VectorMatch] = []
            for item in raw_matches:
                matches.append(
                    VectorMatch(
                        id=str(_extract_attr(item, "id", "")),
                        score=float(_extract_attr(item, "score", 0.0)),
                        metadata=dict(_extract_attr(item, "metadata", {}) or {}),
                    )
                )
            return matches

        try:
            return await asyncio.to_thread(_query)
        except PineconeStoreError:
            raise
        except Exception as exc:
            raise PineconeStoreError(
                "Failed to query Pinecone session namespace.",
                cause=exc,
                context={"pinecone_namespace": namespace},
            ) from exc

    async def purge_namespace(self, namespace: str) -> None:
        """Idempotently delete all vectors in a session namespace and verify zero remain."""
        if not namespace.startswith("sess_") or namespace == "sess_":
            raise PineconeStoreError(
                "Refusing to delete non-session Pinecone namespace.",
                context={"pinecone_namespace": namespace},
            )

        index = self._get_index()
        timeout = self._settings.pinecone_verify_timeout_seconds

        def _delete_and_verify() -> None:
            try:
                retry_sync(
                    lambda: index.delete(delete_all=True, namespace=namespace),
                    should_retry=_is_retryable_pinecone_error,
                )
            except Exception as exc:
                if not _is_not_found_error(exc):
                    raise

            deadline = time.monotonic() + timeout
            while True:
                stats = retry_sync(
                    lambda: index.describe_index_stats(),
                    should_retry=_is_retryable_pinecone_error,
                )
                namespaces = _extract_attr(stats, "namespaces", {}) or {}
                ns_stats = namespaces.get(namespace)
                vector_count = (
                    int(_extract_attr(ns_stats, "vector_count", 0))
                    if ns_stats is not None
                    else 0
                )
                if vector_count == 0:
                    return
                if time.monotonic() >= deadline:
                    raise PineconeStoreError(
                        "Pinecone namespace cleanup verification timed out.",
                        context={
                            "pinecone_namespace": namespace,
                            "remaining_vectors": vector_count,
                        },
                    )
                time.sleep(0.25)

        try:
            await asyncio.to_thread(_delete_and_verify)
            logger.info(
                "pinecone_namespace_purged",
                extra={"pinecone_namespace": namespace},
            )
        except PineconeStoreError:
            raise
        except Exception as exc:
            raise PineconeStoreError(
                "Failed to delete Pinecone session namespace.",
                cause=exc,
                context={"pinecone_namespace": namespace},
            ) from exc
