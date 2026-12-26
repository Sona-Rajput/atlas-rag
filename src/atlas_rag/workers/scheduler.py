"""Background cleanup scheduler and standalone worker entrypoint."""

import asyncio
import signal

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from atlas_rag.core.config import Settings, get_settings
from atlas_rag.core.logging import configure_logging, get_logger
from atlas_rag.db.engine import create_engine_and_sessionmaker
from atlas_rag.db.repositories.session_repo import SessionRepository
from atlas_rag.services.pinecone_store import PineconeVectorStore
from atlas_rag.services.s3_storage import S3StorageService
from atlas_rag.workers.cleanup_worker import SessionCleanupWorker

logger = get_logger(__name__)


async def run_cleanup_sweep(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    *,
    s3_storage: S3StorageService | None = None,
    pinecone_store: PineconeVectorStore | None = None,
) -> int:
    """Execute one scheduled sweep of expired and failed sessions."""
    s3 = s3_storage or S3StorageService(settings)
    pinecone = pinecone_store or PineconeVectorStore(settings)
    async with session_factory() as db:
        repo = SessionRepository(db)
        worker = SessionCleanupWorker(
            session_repo=repo,
            s3_storage=s3,
            pinecone_store=pinecone,
            settings=settings,
        )
        results = await worker.run_due_cleanups()
        if results:
            logger.info("scheduled_cleanup_sweep_finished", extra={"cleaned_count": len(results)})
        return len(results)


def create_cleanup_scheduler(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
) -> AsyncIOScheduler:
    """Build an APScheduler instance running periodic cleanup sweeps."""
    scheduler = AsyncIOScheduler(timezone="UTC")
    scheduler.add_job(
        run_cleanup_sweep,
        trigger="interval",
        seconds=settings.cleanup_interval_seconds,
        args=[session_factory, settings],
        id="atlas_rag_session_cleanup",
        max_instances=1,
        coalesce=True,
        replace_existing=True,
    )
    return scheduler


async def run_standalone_worker() -> None:
    """Standalone background worker process entrypoint."""
    settings = get_settings()
    configure_logging(settings.log_level)
    engine, session_factory = create_engine_and_sessionmaker(settings.database_url)
    scheduler = create_cleanup_scheduler(session_factory, settings)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop_event.set)

    scheduler.start()
    logger.info(
        "standalone_cleanup_worker_started",
        extra={"interval_seconds": settings.cleanup_interval_seconds},
    )
    try:
        await stop_event.wait()
    finally:
        scheduler.shutdown(wait=True)
        await engine.dispose()
        logger.info("standalone_cleanup_worker_stopped")


if __name__ == "__main__":
    asyncio.run(run_standalone_worker())
