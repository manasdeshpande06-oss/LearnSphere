"""FastAPI entrypoint for LearnSphere AI."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import auth, dashboard, ingest, query, recall, study
from app.config import get_settings
from app.db.database import init_db
from app.exceptions import LLMServiceError


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize relational database tables on startup."""
    init_db()
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    application = FastAPI(
        title="LearnSphere AI",
        description="Multi-Modal RAG & Active Recall Engine",
        version="0.1.0",
        lifespan=lifespan,
    )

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

    return application


app = create_app()
