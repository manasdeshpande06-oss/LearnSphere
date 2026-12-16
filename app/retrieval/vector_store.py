"""PostgreSQL + pgvector (with SQLite fallback) vector store with strict user_id and source_id filtering."""

from __future__ import annotations

import json
import logging
import math
import threading
from collections.abc import Sequence
from contextlib import contextmanager
from typing import Any, Iterator

from pydantic import BaseModel
from sqlalchemy import Engine, create_engine, select, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings, get_settings
from app.db.database import get_engine, init_db
from app.db.models import DocumentChunks
from app.ingestion.schemas import DocumentChunk, SourceType

logger = logging.getLogger(__name__)


class RetrievedChunk(BaseModel):
    """Chunk payload returned from vector, BM25, or reranked retrieval."""

    chunk_id: str
    user_id: int
    source_id: str
    source_name: str
    source_type: SourceType
    chunk_index: int
    text: str
    token_count: int
    page_number: int | None = None
    start_sec: float | None = None
    citation_label: str
    score: float = 0.0
    retrieval_method: str = "dense"
    ingestion_method: str | None = None


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors in pure Python."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b, strict=True):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        norm_a += fa * fa
        norm_b += fb * fb
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    if denom <= 0.0:
        return 0.0
    return dot / denom


class PgVectorStore:
    """SQLAlchemy + pgvector store supporting PostgreSQL (Neon/Render) and SQLite fallback."""

    def __init__(
        self,
        engine: Engine | None = None,
        session_factory: sessionmaker[Session] | None = None,
        location: str | None = None,
        settings: Settings | None = None,
        app_env: str | None = None,
        **_: Any,
    ) -> None:
        cfg = settings or get_settings()
        self._app_env = (app_env if app_env is not None else cfg.app_env).strip().lower()
        self._session_factory = session_factory
        self._init_lock = threading.Lock()
        self._initialized_engines: set[int] = set()

        if engine is not None:
            self._engine: Engine | None = engine
            init_db(self._engine)
            self._initialized_engines.add(id(self._engine))
        elif location == ":memory:":
            self._engine = create_engine(
                "sqlite://",
                connect_args={"check_same_thread": False},
                poolclass=StaticPool,
            )
            init_db(self._engine)
            self._initialized_engines.add(id(self._engine))
        else:
            self._engine = None

    def _resolve_engine(self) -> Engine:
        engine = self._engine or get_engine()
        engine_key = id(engine)
        if engine_key not in self._initialized_engines:
            with self._init_lock:
                if engine_key not in self._initialized_engines:
                    init_db(engine)
                    self._initialized_engines.add(engine_key)
        return engine

    @contextmanager
    def _session(self) -> Iterator[Session]:
        if self._session_factory is not None:
            session = self._session_factory()
        else:
            engine = self._resolve_engine()
            factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
            session = factory()
        try:
            yield session
        finally:
            session.close()

    @staticmethod
    def _row_to_chunk(
        row: DocumentChunks,
        score: float = 0.0,
        method: str = "dense",
    ) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=str(row.chunk_id),
            user_id=int(row.user_id),
            source_id=str(row.source_id),
            source_name=str(row.source_name),
            source_type=row.source_type,  # type: ignore[arg-type]
            chunk_index=int(row.chunk_index),
            text=str(row.chunk_text),
            token_count=int(row.token_count),
            page_number=row.page_number,
            start_sec=row.start_sec,
            citation_label=str(row.citation_label),
            score=float(score),
            retrieval_method=method,
            ingestion_method=row.ingestion_method,
        )

    def check_ready(self) -> None:
        """Verify database and pgvector extension readiness (raises on failure)."""
        with self._session() as session:
            session.execute(text("SELECT 1"))
            dialect = session.bind.dialect.name if session.bind is not None else ""
            if dialect == "postgresql":
                has_vector = session.execute(
                    text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
                ).scalar()
                if not has_vector:
                    raise RuntimeError("pgvector extension is not enabled in PostgreSQL.")
            session.execute(select(DocumentChunks.id).limit(1)).all()

    def upsert_chunks(
        self,
        user_id: int,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        """Upsert document chunks with metadata and embeddings into `document_chunks`."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have identical lengths.")

        chunk_ids = [chunk.chunk_id for chunk in chunks]
        with self._session() as session:
            existing_rows = (
                session.query(DocumentChunks)
                .filter(
                    DocumentChunks.user_id == user_id,
                    DocumentChunks.chunk_id.in_(chunk_ids),
                )
                .all()
            )
            existing_by_id = {row.chunk_id: row for row in existing_rows}

            new_rows: list[DocumentChunks] = []
            for chunk, raw_vec in zip(chunks, embeddings, strict=True):
                vec = [float(v) for v in raw_vec]
                metadata_payload = {
                    "source_name": chunk.source_name,
                    "source_type": chunk.source_type,
                    "chunk_index": chunk.chunk_index,
                    "token_count": chunk.token_count,
                    "page_number": chunk.page_number,
                    "start_sec": chunk.start_sec,
                    "citation_label": chunk.citation_label,
                    "ingestion_method": chunk.ingestion_method,
                }
                existing = existing_by_id.get(chunk.chunk_id)
                if existing is not None:
                    existing.source_id = chunk.source_id
                    existing.source_name = chunk.source_name
                    existing.source_type = chunk.source_type
                    existing.chunk_index = chunk.chunk_index
                    existing.chunk_text = chunk.text
                    existing.token_count = chunk.token_count
                    existing.page_number = chunk.page_number
                    existing.start_sec = chunk.start_sec
                    existing.citation_label = chunk.citation_label
                    existing.ingestion_method = chunk.ingestion_method
                    existing.metadata_json = json.dumps(metadata_payload)
                    existing.embedding_dim = len(vec)
                    existing.embedding = vec
                else:
                    new_rows.append(
                        DocumentChunks(
                            user_id=user_id,
                            source_id=chunk.source_id,
                            source_name=chunk.source_name,
                            source_type=chunk.source_type,
                            chunk_id=chunk.chunk_id,
                            chunk_index=chunk.chunk_index,
                            chunk_text=chunk.text,
                            token_count=chunk.token_count,
                            page_number=chunk.page_number,
                            start_sec=chunk.start_sec,
                            citation_label=chunk.citation_label,
                            ingestion_method=chunk.ingestion_method,
                            metadata_json=json.dumps(metadata_payload),
                            embedding_dim=len(vec),
                            embedding=vec,
                        )
                    )

            if new_rows:
                session.add_all(new_rows)
            session.commit()
            return len(chunks)

    def search_dense(
        self,
        user_id: int,
        query_embedding: Sequence[float],
        top_k: int = 10,
        source_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Run dense cosine similarity search filtered by user_id and optional source_id."""
        query_vec = [float(v) for v in query_embedding]
        if not query_vec or top_k <= 0:
            return []

        query_dim = len(query_vec)
        with self._session() as session:
            filters = [
                DocumentChunks.user_id == user_id,
                DocumentChunks.embedding_dim == query_dim,
            ]
            if source_id is not None:
                filters.append(DocumentChunks.source_id == str(source_id))

            dialect = session.bind.dialect.name if session.bind is not None else ""
            if dialect == "postgresql":
                distance_expr = DocumentChunks.embedding.cosine_distance(query_vec)
                stmt = (
                    select(DocumentChunks, distance_expr.label("distance"))
                    .where(*filters)
                    .order_by(distance_expr.asc())
                    .limit(top_k)
                )
                rows = session.execute(stmt).all()
                return [
                    self._row_to_chunk(
                        row,
                        score=1.0 - float(distance if distance is not None else 1.0),
                        method="dense",
                    )
                    for row, distance in rows
                ]

            rows = session.query(DocumentChunks).filter(*filters).all()
            scored: list[tuple[float, DocumentChunks]] = [
                (_cosine_similarity(query_vec, row.embedding), row) for row in rows
            ]
            scored.sort(key=lambda item: item[0], reverse=True)
            return [
                self._row_to_chunk(row, score=score, method="dense")
                for score, row in scored[:top_k]
            ]

    def get_chunks(
        self,
        user_id: int,
        source_id: str | None = None,
        limit: int = 1000,
    ) -> list[RetrievedChunk]:
        """Fetch stored chunks for a user (and optional source_id) ordered by chunk_index."""
        with self._session() as session:
            query = session.query(DocumentChunks).filter(DocumentChunks.user_id == user_id)
            if source_id is not None:
                query = query.filter(DocumentChunks.source_id == str(source_id))
            rows = (
                query.order_by(DocumentChunks.source_id.asc(), DocumentChunks.chunk_index.asc())
                .limit(limit)
                .all()
            )
            return [self._row_to_chunk(row, score=0.0, method="stored") for row in rows]

    def get_representative_chunks(
        self,
        user_id: int,
        source_id: str | int | None = None,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        """Sample the first 3 intro chunks plus evenly spaced chunks across the source(s)."""
        if limit <= 0:
            return []

        with self._session() as session:
            query = session.query(DocumentChunks).filter(DocumentChunks.user_id == user_id)
            if source_id is not None:
                query = query.filter(DocumentChunks.source_id == str(source_id))
            rows = (
                query.order_by(DocumentChunks.source_id.asc(), DocumentChunks.chunk_index.asc())
                .limit(2000)
                .all()
            )

        if not rows:
            return []

        all_chunks = [
            self._row_to_chunk(row, score=1.0, method="representative")
            for row in rows
        ]
        if len(all_chunks) <= limit:
            return [chunk.model_dump() for chunk in all_chunks]

        head_count = min(3, limit)
        selected: list[RetrievedChunk] = list(all_chunks[:head_count])
        tail = all_chunks[head_count:]
        tail_slots = limit - head_count

        if tail_slots == 1 and tail:
            selected.append(tail[len(tail) // 2])
        elif tail_slots > 1 and tail:
            seen_indices: set[int] = set()
            for slot in range(tail_slots):
                pos = round(slot * (len(tail) - 1) / (tail_slots - 1))
                if pos not in seen_indices:
                    seen_indices.add(pos)
                    selected.append(tail[pos])

        return [chunk.model_dump() for chunk in selected]

    def delete_user_chunks(self, user_id: int) -> None:
        """Delete all stored chunks owned by `user_id`."""
        with self._session() as session:
            session.query(DocumentChunks).filter(DocumentChunks.user_id == user_id).delete(
                synchronize_session=False
            )
            session.commit()


# Backward-compatible alias for older tests/imports during transition
QdrantVectorStore = PgVectorStore
