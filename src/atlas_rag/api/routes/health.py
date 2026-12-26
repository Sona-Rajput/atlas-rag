"""Health and readiness probe endpoints."""

from fastapi import APIRouter, Request
from sqlalchemy import text

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
async def liveness() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@router.get("/ready")
async def readiness(request: Request) -> dict[str, str]:
    """Readiness probe verifying database connectivity."""
    async with request.app.state.session_factory() as db:
        await db.execute(text("SELECT 1"))
    return {"status": "ready"}
