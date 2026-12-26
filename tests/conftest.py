"""Shared pytest fixtures and lightweight fakes for S3, Pinecone, Embeddings, and LLM."""

import hashlib
import math
from collections.abc import AsyncIterator, Iterator, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import boto3
import jwt
import pytest
from httpx import ASGITransport, AsyncClient
from moto import mock_aws
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from atlas_rag.core.config import Settings
from atlas_rag.db.engine import create_engine_and_sessionmaker
from atlas_rag.db.models import Base
from atlas_rag.main import create_app
from atlas_rag.services.pinecone_store import PineconeVectorStore
from atlas_rag.services.s3_storage import S3StorageService


class FakePineconeIndex:
    """In-memory Pinecone index double supporting namespaces, filters, and failure injection."""

    def __init__(self) -> None:
        self.namespaces: dict[str, dict[str, dict[str, Any]]] = {}
        self.fail_delete_count: int = 0
        self.delete_404_on_missing: bool = False
        self.eventual_stats_lag_calls: int = 0

    def upsert(self, *, vectors: list[dict[str, Any]], namespace: str) -> dict[str, int]:
        ns_store = self.namespaces.setdefault(namespace, {})
        for vec in vectors:
            ns_store[vec["id"]] = {
                "id": vec["id"],
                "values": list(vec["values"]),
                "metadata": dict(vec["metadata"]),
            }
        return {"upserted_count": len(vectors)}

    @staticmethod
    def _matches_filter(metadata: dict[str, Any], flt: dict[str, Any]) -> bool:
        for field, cond in flt.items():
            if isinstance(cond, dict) and "$eq" in cond:
                if metadata.get(field) != cond["$eq"]:
                    return False
            elif metadata.get(field) != cond:
                return False
        return True

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b, strict=False))
        norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
        norm_b = math.sqrt(sum(y * y for y in b)) or 1.0
        return dot / (norm_a * norm_b)

    def query(
        self,
        *,
        namespace: str,
        vector: list[float],
        top_k: int,
        include_metadata: bool,
        filter: dict[str, Any],
    ) -> dict[str, Any]:
        ns_store = self.namespaces.get(namespace, {})
        scored: list[dict[str, Any]] = []
        for item in ns_store.values():
            if not self._matches_filter(item["metadata"], filter):
                continue
            score = self._cosine(vector, item["values"])
            match: dict[str, Any] = {"id": item["id"], "score": score}
            if include_metadata:
                match["metadata"] = dict(item["metadata"])
            scored.append(match)
        scored.sort(key=lambda m: float(m["score"]), reverse=True)
        return {"matches": scored[:top_k]}

    def delete(self, *, delete_all: bool, namespace: str) -> dict[str, Any]:
        if self.fail_delete_count > 0:
            self.fail_delete_count -= 1
            raise RuntimeError("Simulated Pinecone delete failure")
        if delete_all:
            if namespace not in self.namespaces and self.delete_404_on_missing:
                err = RuntimeError("Namespace not found (404)")
                err.status = 404  # type: ignore[attr-defined]
                raise err
            self.namespaces.pop(namespace, None)
        return {}

    def describe_index_stats(self) -> dict[str, Any]:
        if self.eventual_stats_lag_calls > 0:
            self.eventual_stats_lag_calls -= 1
            return {
                "namespaces": {
                    ns: {"vector_count": max(1, len(vecs))}
                    for ns, vecs in self.namespaces.items()
                }
                or {"_pending": {"vector_count": 1}}
            }
        return {
            "namespaces": {
                ns: {"vector_count": len(vecs)}
                for ns, vecs in self.namespaces.items()
                if len(vecs) > 0
            }
        }


class FakeEmbeddingProvider:
    """Deterministic local embedding generator for tests."""

    def __init__(self, dims: int = 8) -> None:
        self._dims = dims

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            raw = [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(self._dims)]
            norm = math.sqrt(sum(v * v for v in raw)) or 1.0
            vectors.append([v / norm for v in raw])
        return vectors


class FakeLLMProvider:
    """Deterministic LLM stub returning context summary."""

    async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        return f"Answer based on session context ({len(user_prompt)} chars)."


def make_test_settings(database_url: str = "sqlite+aiosqlite:///:memory:") -> Settings:
    """Build deterministic test Settings."""
    return Settings(
        app_env="test",
        log_level="INFO",
        enable_background_scheduler=False,
        jwt_secret_key=SecretStr("test-secret-key-at-least-32-bytes-long"),
        jwt_algorithm="HS256",
        database_url=database_url,
        aws_region="us-east-1",
        s3_bucket_name="test-atlas-rag-bucket",
        pinecone_api_key=SecretStr("pcsk_test_key"),
        pinecone_index_name="test-index",
        pinecone_verify_timeout_seconds=1.5,
        llm_api_key=SecretStr("sk-test-llm-key"),
        session_ttl_minutes=30,
        cleanup_interval_seconds=60,
        cleanup_lease_seconds=300,
        cleanup_max_attempts=3,
    )


def make_jwt_token(
    user_id: str,
    *,
    secret: str = "test-secret-key-at-least-32-bytes-long",
    expired: bool = False,
) -> str:
    """Mint a signed HS256 JWT token for test requests."""
    now = datetime.now(UTC)
    exp = now - timedelta(minutes=5) if expired else now + timedelta(minutes=30)
    return jwt.encode({"sub": user_id, "exp": exp}, secret, algorithm="HS256")


@pytest.fixture
def test_settings(tmp_path: Any) -> Settings:
    db_file = tmp_path / "atlas_rag_test.db"
    return make_test_settings(database_url=f"sqlite+aiosqlite:///{db_file}")


@pytest.fixture
async def db_engine_and_sessionmaker(
    test_settings: Settings,
) -> AsyncIterator[tuple[AsyncEngine, async_sessionmaker[AsyncSession]]]:
    engine, session_factory = create_engine_and_sessionmaker(test_settings.database_url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        yield engine, session_factory
    finally:
        await engine.dispose()


@pytest.fixture
def s3_client_with_versioning(test_settings: Settings) -> Iterator[Any]:
    with mock_aws():
        client = boto3.client("s3", region_name=test_settings.aws_region)
        client.create_bucket(Bucket=test_settings.s3_bucket_name)
        client.put_bucket_versioning(
            Bucket=test_settings.s3_bucket_name,
            VersioningConfiguration={"Status": "Enabled"},
        )
        yield client


@pytest.fixture
def fake_pinecone_index() -> FakePineconeIndex:
    return FakePineconeIndex()


@pytest.fixture
async def api_client(
    test_settings: Settings,
    db_engine_and_sessionmaker: tuple[AsyncEngine, async_sessionmaker[AsyncSession]],
    s3_client_with_versioning: Any,
    fake_pinecone_index: FakePineconeIndex,
) -> AsyncIterator[AsyncClient]:
    _, session_factory = db_engine_and_sessionmaker
    app = create_app(test_settings)
    app.state.session_factory = session_factory
    app.state.s3_storage = S3StorageService(test_settings, client=s3_client_with_versioning)
    app.state.pinecone_store = PineconeVectorStore(test_settings, index=fake_pinecone_index)
    app.state.embedding_provider = FakeEmbeddingProvider()
    app.state.llm_provider = FakeLLMProvider()

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client
    await app.state.engine.dispose()
