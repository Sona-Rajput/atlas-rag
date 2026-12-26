"""FastAPI dependency injection providers."""

from collections.abc import AsyncIterator
from typing import cast

from fastapi import Depends, Header, Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from atlas_rag.core.config import Settings, get_settings
from atlas_rag.core.context import user_id_var
from atlas_rag.core.security import AuthUser, JWTAuthenticator
from atlas_rag.db.repositories.document_repo import DocumentRepository
from atlas_rag.db.repositories.session_repo import SessionRepository
from atlas_rag.services.document_processor import DocumentProcessorService
from atlas_rag.services.embedding_service import (
    EmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
)
from atlas_rag.services.pinecone_store import PineconeVectorStore
from atlas_rag.services.rag_service import LLMProvider, OpenAICompatibleLLMProvider, RagService
from atlas_rag.services.s3_storage import S3StorageService
from atlas_rag.services.session_service import SessionService
from atlas_rag.workers.cleanup_worker import SessionCleanupWorker


def get_app_settings(request: Request) -> Settings:
    """Resolve Settings from app state if overridden, else cached settings."""
    settings = getattr(request.app.state, "settings", None)
    if isinstance(settings, Settings):
        return settings
    return get_settings()


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Yield a scoped async SQLAlchemy session per request."""
    session_factory = cast(
        async_sessionmaker[AsyncSession],
        request.app.state.session_factory,
    )
    async with session_factory() as db:
        yield db


async def get_current_user(
    authorization: str | None = Header(default=None),
    settings: Settings = Depends(get_app_settings),
) -> AuthUser:
    """Authenticate caller via Bearer JWT and bind user_id to logging context."""
    authenticator = JWTAuthenticator(settings)
    user = authenticator.verify_bearer_token(authorization)
    user_id_var.set(user.user_id)
    return user


def get_s3_storage(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> S3StorageService:
    """Return shared S3StorageService from app state or build default."""
    svc = getattr(request.app.state, "s3_storage", None)
    if isinstance(svc, S3StorageService):
        return svc
    return S3StorageService(settings)


def get_pinecone_store(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> PineconeVectorStore:
    """Return shared PineconeVectorStore from app state or build default."""
    store = getattr(request.app.state, "pinecone_store", None)
    if isinstance(store, PineconeVectorStore):
        return store
    return PineconeVectorStore(settings)


def get_embedding_provider(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> EmbeddingProvider:
    """Return configured EmbeddingProvider."""
    provider = getattr(request.app.state, "embedding_provider", None)
    if provider is not None:
        return cast(EmbeddingProvider, provider)
    return OpenAICompatibleEmbeddingProvider(settings)


def get_llm_provider(
    request: Request,
    settings: Settings = Depends(get_app_settings),
) -> LLMProvider:
    """Return configured LLMProvider."""
    provider = getattr(request.app.state, "llm_provider", None)
    if provider is not None:
        return cast(LLMProvider, provider)
    return OpenAICompatibleLLMProvider(settings)


def get_session_repository(db: AsyncSession = Depends(get_db_session)) -> SessionRepository:
    return SessionRepository(db)


def get_document_repository(db: AsyncSession = Depends(get_db_session)) -> DocumentRepository:
    return DocumentRepository(db)


def get_session_service(
    repo: SessionRepository = Depends(get_session_repository),
    settings: Settings = Depends(get_app_settings),
) -> SessionService:
    return SessionService(repo=repo, settings=settings)


def get_cleanup_worker(
    repo: SessionRepository = Depends(get_session_repository),
    s3_storage: S3StorageService = Depends(get_s3_storage),
    pinecone_store: PineconeVectorStore = Depends(get_pinecone_store),
    settings: Settings = Depends(get_app_settings),
) -> SessionCleanupWorker:
    return SessionCleanupWorker(
        session_repo=repo,
        s3_storage=s3_storage,
        pinecone_store=pinecone_store,
        settings=settings,
    )


def get_document_processor(
    settings: Settings = Depends(get_app_settings),
    session_service: SessionService = Depends(get_session_service),
    document_repo: DocumentRepository = Depends(get_document_repository),
    s3_storage: S3StorageService = Depends(get_s3_storage),
    pinecone_store: PineconeVectorStore = Depends(get_pinecone_store),
    embedding_provider: EmbeddingProvider = Depends(get_embedding_provider),
    cleanup_worker: SessionCleanupWorker = Depends(get_cleanup_worker),
) -> DocumentProcessorService:
    return DocumentProcessorService(
        settings=settings,
        session_service=session_service,
        document_repo=document_repo,
        s3_storage=s3_storage,
        pinecone_store=pinecone_store,
        embedding_provider=embedding_provider,
        cleanup_worker=cleanup_worker,
    )


def get_rag_service(
    session_service: SessionService = Depends(get_session_service),
    embedding_provider: EmbeddingProvider = Depends(get_embedding_provider),
    pinecone_store: PineconeVectorStore = Depends(get_pinecone_store),
    llm_provider: LLMProvider = Depends(get_llm_provider),
) -> RagService:
    return RagService(
        session_service=session_service,
        embedding_provider=embedding_provider,
        pinecone_store=pinecone_store,
        llm_provider=llm_provider,
    )
