"""Protected document ingestion routes for PDFs and YouTube transcripts."""

from __future__ import annotations

import logging
import os
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.auth.rate_limit import rate_limit_by_user
from app.auth.security import get_current_user
from app.cache.query_cache import QueryCache
from app.config import get_settings
from app.db.database import get_db
from app.db.models import Documents, Users
from app.dependencies import get_embedder, get_query_cache, get_vector_store
from app.ingestion.chunker import chunk_segments
from app.ingestion.pdf_parser import parse_pdf
from app.ingestion.youtube_parser import parse_youtube
from app.retrieval.embedder import Embedder
from app.retrieval.vector_store import PgVectorStore

router = APIRouter(prefix="/ingest", tags=["ingest"])
sources_router = APIRouter(tags=["ingest"])
logger = logging.getLogger(__name__)


class IngestResponse(BaseModel):
    """Response returned after ingesting and indexing a PDF or YouTube source."""

    source_id: str
    source_name: str
    chunks_indexed: int


class YouTubeIngestRequest(BaseModel):
    """Payload for YouTube URL ingestion."""

    url: str = Field(..., min_length=5, max_length=200)


class DocumentSummaryResponse(BaseModel):
    """Serialized ingested document metadata for sidebar display."""

    source_id: str
    source_name: str
    source_type: str
    source_uri: str | None = None
    chunk_count: int
    created_at: datetime


_UPLOAD_READ_CHUNK_BYTES = 1024 * 1024


@router.post(
    "/pdf",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_by_user("ingest", lambda s: s.rate_limit_ingest_per_hour, 3600.0))],
)
def ingest_pdf(
    file: UploadFile = File(...),
    current_user: Users = Depends(get_current_user),
    db: Session = Depends(get_db),
    vector_store: PgVectorStore = Depends(get_vector_store),
    embedder: Embedder = Depends(get_embedder),
    query_cache: QueryCache = Depends(get_query_cache),
) -> IngestResponse:
    """Upload a PDF, extract page-aware chunks, embed, index in pgvector, and record in SQL."""
    filename = Path(file.filename or "document.pdf").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files (.pdf) are supported.",
        )

    settings = get_settings()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    source_id = uuid.uuid4().hex
    tmp_path: str | None = None
    try:
        total_bytes = 0
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp_path = tmp.name
            while True:
                chunk = file.file.read(_UPLOAD_READ_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"Uploaded PDF exceeds maximum size limit of {settings.max_upload_mb} MB.",
                    )
                tmp.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded PDF file is empty.",
            )

        segments = parse_pdf(
            tmp_path,
            source_id=source_id,
            source_name=filename,
            max_pages=settings.max_pdf_pages,
        )
        chunks = chunk_segments(segments)
        embeddings = embedder.embed_texts([c.text for c in chunks])
        indexed = vector_store.upsert_chunks(
            user_id=current_user.id,
            chunks=chunks,
            embeddings=embeddings,
        )
    except ValueError as exc:
        logger.warning("PDF ingestion rejected for %r: %s", filename, exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    doc = Documents(
        user_id=current_user.id,
        source_id=source_id,
        source_name=filename,
        source_type="pdf",
        source_uri=filename,
        chunk_count=indexed,
    )
    db.add(doc)
    db.commit()
    query_cache.invalidate_user(current_user.id)

    return IngestResponse(
        source_id=source_id,
        source_name=filename,
        chunks_indexed=indexed,
    )


@router.post(
    "/youtube",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_by_user("ingest", lambda s: s.rate_limit_ingest_per_hour, 3600.0))],
)
def ingest_youtube(
    payload: YouTubeIngestRequest,
    current_user: Users = Depends(get_current_user),
    db: Session = Depends(get_db),
    vector_store: PgVectorStore = Depends(get_vector_store),
    embedder: Embedder = Depends(get_embedder),
    query_cache: QueryCache = Depends(get_query_cache),
) -> IngestResponse:
    """Fetch timestamped YouTube transcript, chunk, embed, index in pgvector, and record in SQL."""
    source_id = uuid.uuid4().hex
    try:
        segments = parse_youtube(payload.url, source_id=source_id)
        chunks = chunk_segments(segments)
    except ValueError as exc:
        logger.warning("YouTube ingestion rejected for %r: %s", payload.url, exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    source_name = chunks[0].source_name
    embeddings = embedder.embed_texts([c.text for c in chunks])
    indexed = vector_store.upsert_chunks(
        user_id=current_user.id,
        chunks=chunks,
        embeddings=embeddings,
    )

    doc = Documents(
        user_id=current_user.id,
        source_id=source_id,
        source_name=source_name,
        source_type="youtube",
        source_uri=payload.url,
        chunk_count=indexed,
    )
    db.add(doc)
    db.commit()
    query_cache.invalidate_user(current_user.id)

    return IngestResponse(
        source_id=source_id,
        source_name=source_name,
        chunks_indexed=indexed,
    )


@router.get("/documents", response_model=list[DocumentSummaryResponse])
@sources_router.get("/documents", response_model=list[DocumentSummaryResponse])
@sources_router.get("/sources", response_model=list[DocumentSummaryResponse])
def list_documents(
    current_user: Users = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[DocumentSummaryResponse]:
    """Return all ingested documents owned by the authenticated user."""
    docs = (
        db.query(Documents)
        .filter(Documents.user_id == current_user.id)
        .order_by(Documents.created_at.desc())
        .all()
    )
    return [
        DocumentSummaryResponse(
            source_id=d.source_id,
            source_name=d.source_name,
            source_type=d.source_type,
            source_uri=d.source_uri,
            chunk_count=d.chunk_count,
            created_at=d.created_at,
        )
        for d in docs
    ]

