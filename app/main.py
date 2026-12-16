"""FastAPI entrypoint for LearnSphere AI."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.api import auth, dashboard, ingest, query, recall, study
from app.config import Settings, get_settings
from app.db.database import SessionLocal, get_db, get_engine, init_db
from app.dependencies import get_embedder, get_reranker, get_vector_store
from app.exceptions import LLMServiceError

logger = logging.getLogger(__name__)
_VMRSS_RE = re.compile(r"^VmRSS:\s*(\d+)\s*kB", re.MULTILINE)
_DEFAULT_JWT_SECRET = "change-me-use-a-32-byte-secret-key"


def _read_rss_mb() -> float | None:
    """Read resident set size from `/proc/self/status` on Linux, returning None elsewhere."""
    proc_status = Path("/proc/self/status")
    try:
        if not proc_status.exists():
            return None
        content = proc_status.read_text(encoding="utf-8")
        match = _VMRSS_RE.search(content)
        if not match:
            return None
        return round(int(match.group(1)) / 1024.0, 2)
    except Exception:
        return None


def validate_production_settings(settings: Settings) -> None:
    """Enforce mandatory security and persistence settings when APP_ENV=production."""
    if settings.app_env.strip().lower() != "production":
        return

    errors: list[str] = []
    jwt_secret = settings.jwt_secret.strip()
    if jwt_secret == _DEFAULT_JWT_SECRET or len(jwt_secret) < 32:
        errors.append("JWT_SECRET must be changed from the default and be at least 32 characters.")
    if not settings.gemini_api_key.strip():
        errors.append("GEMINI_API_KEY must be set in production.")
    if settings.database_url.strip().lower().startswith("sqlite"):
        errors.append("DATABASE_URL must point to PostgreSQL in production (sqlite is not persistent).")
    if not settings.cors_origins:
        errors.append("CORS_ORIGINS must contain at least one allowed origin in production.")

    if errors:
        raise RuntimeError("Invalid production configuration: " + " ".join(errors))

    if not (settings.qdrant_url or "").strip():
        logger.warning(
            "QDRANT_URL is empty in production; local Qdrant storage is ephemeral on Render and "
            "vectors will be lost across restarts/redeploys."
        )


def _warmup_models(application: FastAPI) -> None:
    """Best-effort background preloading of local embedding and reranking models."""
    t0 = time.perf_counter()
    try:
        embedder_factory = application.dependency_overrides.get(get_embedder, get_embedder)
        reranker_factory = application.dependency_overrides.get(get_reranker, get_reranker)
        embedder = embedder_factory()
        embedder.embed_query("warmup")
        reranker = reranker_factory()
        if hasattr(reranker, "_get_ranker"):
            reranker._get_ranker()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "Background model warmup complete in %.1f ms (rss_mb=%s).",
            elapsed_ms,
            _read_rss_mb(),
        )
    except Exception as exc:
        logger.warning("Background model warmup failed (non-fatal): %s", exc)


def _run_demo_cleanup_once(application: FastAPI) -> None:
    """Best-effort cleanup of expired throwaway demo accounts."""
    try:
        db = SessionLocal()
        try:
            vs_factory = application.dependency_overrides.get(get_vector_store, get_vector_store)
            auth.cleanup_expired_demo_users(db=db, vector_store=vs_factory())
        finally:
            db.close()
    except Exception as exc:
        logger.warning("Scheduled demo cleanup error (non-fatal): %s", exc)


async def _hourly_demo_cleanup_loop(application: FastAPI) -> None:
    """Run expired demo account cleanup every hour while the server is running."""
    while True:
        await asyncio.sleep(3600)
        await asyncio.to_thread(_run_demo_cleanup_once, application)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Validate production settings, initialize DB tables, and trigger background warmup."""
    settings = get_settings()
    validate_production_settings(settings)
    init_db()
    cleanup_task: asyncio.Task | None = None
    if not os.getenv("PYTEST_CURRENT_TEST"):
        threading.Thread(
            target=_warmup_models,
            args=(application,),
            name="model-warmup",
            daemon=True,
        ).start()
        threading.Thread(
            target=_run_demo_cleanup_once,
            args=(application,),
            name="demo-cleanup-startup",
            daemon=True,
        ).start()
        cleanup_task = asyncio.create_task(_hourly_demo_cleanup_loop(application))
    try:
        yield
    finally:
        if cleanup_task is not None:
            cleanup_task.cancel()
            try:
                await cleanup_task
            except asyncio.CancelledError:
                pass


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    application = FastAPI(
        title="LearnSphere AI",
        description="Multi-Modal RAG & Active Recall Engine",
        version="0.1.0",
        lifespan=lifespan,
    )

    if settings.app_env.strip().lower() == "production":
        allowed_origins = list(dict.fromkeys(settings.cors_origins))
    else:
        allowed_origins = list(
            dict.fromkeys(
                [
                    "http://localhost:5173",
                    "http://127.0.0.1:5173",
                    *settings.cors_origins,
                ]
            )
        )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(LLMServiceError)
    async def llm_service_exception_handler(
        _request: Request, exc: LLMServiceError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "detail": str(exc),
                "error_type": "llm_service_unavailable",
            },
        )

    application.include_router(auth.router, prefix="/api")
    application.include_router(ingest.router, prefix="/api")
    application.include_router(query.router, prefix="/api")
    application.include_router(recall.router, prefix="/api")
    application.include_router(study.router, prefix="/api")
    application.include_router(dashboard.router, prefix="/api")

    @application.get("/health", tags=["health"])
    def health_check() -> dict[str, str]:
        """Return service health status."""
        return {"status": "ok", "service": "learnsphere-ai"}

    @application.get("/health/ready", tags=["health"])
    def readiness_check() -> dict[str, Any]:
        """Non-throwing readiness and memory diagnostic check."""
        db_status = "error"
        qdrant_status = "error"
        embedder_loaded = False
        reranker_loaded = False

        try:
            db_override = application.dependency_overrides.get(get_db)
            if db_override is not None:
                gen = db_override()
                session = next(gen)
                try:
                    session.execute(text("SELECT 1"))
                    db_status = "ok"
                finally:
                    try:
                        next(gen)
                    except StopIteration:
                        pass
                    gen.close()
            else:
                with get_engine().connect() as conn:
                    conn.execute(text("SELECT 1"))
                db_status = "ok"
        except Exception as exc:
            db_status = f"error: {type(exc).__name__}"

        try:
            vs_factory = application.dependency_overrides.get(get_vector_store, get_vector_store)
            store = vs_factory()
            store._client.get_collections()
            qdrant_status = "ok"
        except Exception as exc:
            qdrant_status = f"error: {type(exc).__name__}"

        try:
            emb_factory = application.dependency_overrides.get(get_embedder, get_embedder)
            emb = emb_factory()
            embedder_loaded = (
                getattr(emb, "_model", None) is not None
                or getattr(emb, "_client", None) is not None
            )
        except Exception:
            embedder_loaded = False

        try:
            rr_factory = application.dependency_overrides.get(get_reranker, get_reranker)
            rr = rr_factory()
            reranker_loaded = getattr(rr, "_ranker", None) is not None
        except Exception:
            reranker_loaded = False

        overall = "ready" if (db_status == "ok" and qdrant_status == "ok") else "degraded"
        return {
            "status": overall,
            "db": db_status,
            "qdrant": qdrant_status,
            "embedder_loaded": embedder_loaded,
            "reranker_loaded": reranker_loaded,
            "rss_mb": _read_rss_mb(),
        }

    return application


app = create_app()
