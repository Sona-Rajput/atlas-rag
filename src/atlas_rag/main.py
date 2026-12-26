"""FastAPI application factory and lifecycle management."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from atlas_rag.api.exception_handlers import register_exception_handlers
from atlas_rag.api.middleware import RequestContextMiddleware
from atlas_rag.api.routes.documents import router as documents_router
from atlas_rag.api.routes.health import router as health_router
from atlas_rag.api.routes.query import router as query_router
from atlas_rag.api.routes.sessions import router as sessions_router
from atlas_rag.core.config import Settings, get_settings
from atlas_rag.core.logging import configure_logging, get_logger
from atlas_rag.db.engine import create_engine_and_sessionmaker
from atlas_rag.services.pinecone_store import PineconeVectorStore
from atlas_rag.services.s3_storage import S3StorageService
from atlas_rag.workers.scheduler import create_cleanup_scheduler

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    engine, session_factory = create_engine_and_sessionmaker(resolved_settings.database_url)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        scheduler = None
        if resolved_settings.enable_background_scheduler:
            scheduler = create_cleanup_scheduler(session_factory, resolved_settings)
            scheduler.start()
            logger.info(
                "background_cleanup_scheduler_started",
                extra={"interval_seconds": resolved_settings.cleanup_interval_seconds},
            )
        try:
            yield
        finally:
            if scheduler is not None:
                scheduler.shutdown(wait=False)
            await engine.dispose()

    app = FastAPI(
        title="Atlas RAG Session Storage API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.s3_storage = S3StorageService(resolved_settings)
    app.state.pinecone_store = PineconeVectorStore(resolved_settings)

    app.add_middleware(RequestContextMiddleware)
    register_exception_handlers(app)

    app.include_router(health_router)
    app.include_router(sessions_router)
    app.include_router(documents_router)
    app.include_router(query_router)

    return app


app = create_app()
