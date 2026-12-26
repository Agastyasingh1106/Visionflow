import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import anomaly, detections, events, interactions, tracks, verification, videos, zones
from app.core.config import settings
from app.core.database import Base, engine
from app.core.migrations import run_schema_migrations
from app.models import db_models  # noqa: F401 - register ORM models before create_all

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    settings.ensure_directories()
    logger.info("Initializing database tables and schema migrations...")
    Base.metadata.create_all(bind=engine)
    run_schema_migrations(engine)
    logger.info("VisionFlow API (Phase 4) ready.")
    yield


app = FastAPI(
    title="VisionFlow API",
    description=(
        "Phase 4: Event reconstruction, NetworkX Event Relationship Graph, "
        "and deterministic review-priority anomaly scoring."
    ),
    version="0.4.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(videos.router, prefix="/api")
app.include_router(detections.router, prefix="/api")
app.include_router(tracks.router, prefix="/api")
app.include_router(zones.router, prefix="/api")
app.include_router(interactions.router, prefix="/api")
app.include_router(events.router, prefix="/api")
app.include_router(verification.router, prefix="/api")
app.include_router(anomaly.router, prefix="/api")


@app.get("/api/health", tags=["health"])
def health_check() -> dict[str, str]:
    return {"status": "ok", "phase": "4"}
