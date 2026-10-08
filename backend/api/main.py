"""FastAPI application: routers, security middleware, and lifecycle hooks."""

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.api.deps import require_api_key
from backend.api.routers import agent, insights, knowledge
from backend.config.settings import settings
from backend.database.db import DatabaseRepository
from ml.models.registry import ModelRegistry

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Mark sessions left running by a stopped server as interrupted (resumable)."""
    interrupted = DatabaseRepository.mark_interrupted_sessions()
    if interrupted:
        logger.info("Marked %s previous session(s) as interrupted", interrupted)
    DatabaseRepository.sync_model_registry(ModelRegistry().get_models())
    yield


app = FastAPI(
    title=f"{settings.PROJECT_NAME} API",
    version=settings.VERSION,
    description="Plan-and-execute agent runtime with verified tool use and a learning tool policy.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response


protected = [Depends(require_api_key)]
app.include_router(agent.router, prefix=settings.API_V1_STR, dependencies=protected)
app.include_router(knowledge.router, prefix=settings.API_V1_STR, dependencies=protected)
app.include_router(insights.router, prefix=settings.API_V1_STR, dependencies=protected)


@app.get("/", tags=["system"])
def root():
    return {"message": "Welcome to Darkrai API", "docs": "/docs", "version": settings.VERSION}


@app.get("/health", tags=["system"])
def health():
    """Liveness probe (no authentication, no model loading)."""
    return {"status": "ok"}
