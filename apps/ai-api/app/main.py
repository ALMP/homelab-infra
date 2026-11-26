import asyncio
import contextlib
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.api.routes.ai_requests import router as ai_requests_router
from app.api.routes.mcp import router as mcp_router
from app.core.config import settings
from app.db.session import engine
from app.services.agent import pending_approvals
from app.services.mcp import mcp_manager
from app.services.telegram import poll_forever, telegram_enabled


@asynccontextmanager
async def lifespan(_: FastAPI):
    await mcp_manager.start()
    task = asyncio.create_task(poll_forever()) if telegram_enabled() else None
    try:
        yield
    finally:
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        pending_approvals.clear()
        await mcp_manager.stop()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
)

app.include_router(
    ai_requests_router,
    prefix="/api/v1",
)
app.include_router(
    mcp_router,
    prefix="/api/v1",
)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/ready")
def readiness_check() -> dict[str, str]:
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return {"status": "ready", "database": "connected"}
    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail={"status": "not ready", "database": "disconnected"},
        )


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Welcome to AI Lab API",
        "version": settings.app_version,
    }
