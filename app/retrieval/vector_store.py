"""Qdrant local/server vector store wrapper with strict user_id and source_id filtering."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from app.config import Settings, get_settings
from app.ingestion.schemas import DocumentChunk, SourceType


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


class QdrantVectorStore:
    """Wrapper around `QdrantClient` supporting local path, `:memory:`, or server URL."""

    def __init__(
        self,
        path: str | None = None,
        url: str | None = None,
        api_key: str | None = None,
        collection_name: str | None = None,
        location: str | None = None,
        settings: Settings | None = None,
        app_env: str | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self.collection_name = collection_name or cfg.qdrant_collection
        self._app_env = (app_env if app_env is not None else cfg.app_env).strip().lower()
        resolved_url = url if url is not None else cfg.qdrant_url
        resolved_api_key = api_key if api_key is not None else cfg.qdrant_api_key
        resolved_path = path if path is not None else cfg.qdrant_path
        self._is_remote = bool(location is None and resolved_url)

        if location is not None:
            self._client = QdrantClient(location=location)
        elif resolved_url:
            self._client = QdrantClient(url=resolved_url, api_key=resolved_api_key or None)
        else:
            self._client = QdrantClient(path=resolved_path)

    def _create_payload_indexes(self) -> None:
        """Create Qdrant payload indexes for user_id and source_id on remote/cloud Qdrant."""
        if not self._is_remote:
            return
        for field_name, field_schema in (
            ("user_id", PayloadSchemaType.INTEGER),
            ("source_id", PayloadSchemaType.KEYWORD),
        ):
            try:
                self._client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=field_schema,
                )
            except Exception as exc:
                logger.warning(
                    "Could not create Qdrant payload index %r on %r: %s",
                    field_name,
                    self.collection_name,
                    exc,
                )

    def _get_collection_vector_size(self) -> int | None:
        info = self._client.get_collection(self.collection_name)
        vectors_cfg = getattr(getattr(info, "config", None), "params", None)
        vectors = getattr(vectors_cfg, "vectors", None)
        size = getattr(vectors, "size", None)
        return int(size) if isinstance(size, int) else None

    def _ensure_collection(self, vector_size: int) -> None:
        if not self._client.collection_exists(self.collection_name):
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            self._create_payload_indexes()
            return

        existing_size = self._get_collection_vector_size()
        if existing_size is not None and existing_size != vector_size:
            if self._app_env == "production":
                raise RuntimeError(
                    f"Qdrant collection {self.collection_name!r} vector dimension mismatch "
                    f"(existing={existing_size}, new={vector_size}). Refusing to delete collection "
                    "in production; use a matching collection or recreate it intentionally."
                )
            logger.warning(
                "Qdrant collection %r dimension changed (%d -> %d); recreating collection to match active embedder.",
                self.collection_name,
                existing_size,
                vector_size,
            )
            self._client.delete_collection(self.collection_name)
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
            self._create_payload_indexes()

    @staticmethod
    def _build_filter(user_id: int, source_id: str | None = None) -> Filter:
        conditions = [FieldCondition(key="user_id", match=MatchValue(value=user_id))]
        if source_id is not None:
            conditions.append(FieldCondition(key="source_id", match=MatchValue(value=source_id)))
        return Filter(must=conditions)

    @staticmethod
    def _payload_to_chunk(payload: dict, score: float = 0.0, method: str = "dense") -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=str(payload["chunk_id"]),
            user_id=int(payload["user_id"]),
            source_id=str(payload["source_id"]),
            source_name=str(payload["source_name"]),
            source_type=payload["source_type"],
            chunk_index=int(payload["chunk_index"]),
            text=str(payload["text"]),
            token_count=int(payload["token_count"]),
            page_number=payload.get("page_number"),
            start_sec=payload.get("start_sec"),
            citation_label=str(payload["citation_label"]),
            score=float(score),
            retrieval_method=method,
            ingestion_method=payload.get("ingestion_method"),
        )

    def upsert_chunks(
        self,
        user_id: int,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        """Upsert document chunks with full provenance payload into Qdrant."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have identical lengths.")

        self._ensure_collection(len(embeddings[0]))
        points: list[PointStruct] = []
        for chunk, vector in zip(chunks, embeddings, strict=True):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{user_id}:{chunk.chunk_id}"))
            payload = {
                "user_id": user_id,
                "source_id": chunk.source_id,
                "source_name": chunk.source_name,
                "source_type": chunk.source_type,
                "chunk_id": chunk.chunk_id,
                "chunk_index": chunk.chunk_index,
                "token_count": chunk.token_count,
                "page_number": chunk.page_number,
                "start_sec": chunk.start_sec,
                "citation_label": chunk.citation_label,
                "ingestion_method": chunk.ingestion_method,
                "text": chunk.text,
            }
            points.append(
                PointStruct(
                    id=point_id,
                    vector=[float(v) for v in vector],
                    payload=payload,
                )
            )

        self._client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def search_dense(
        self,
        user_id: int,
        query_embedding: Sequence[float],
        top_k: int = 10,
        source_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Run dense cosine similarity search filtered by user_id and optional source_id."""
        if not self._client.collection_exists(self.collection_name):
            return []

        existing_size = self._get_collection_vector_size()
        if existing_size is not None and existing_size != len(query_embedding):
            logger.warning(
                "Skipping dense search on %r: collection dim %d != query dim %d.",
                self.collection_name,
                existing_size,
                len(query_embedding),
            )
            return []

        response = self._client.query_points(
            collection_name=self.collection_name,
            query=[float(v) for v in query_embedding],
            query_filter=self._build_filter(user_id=user_id, source_id=source_id),
            limit=top_k,
            with_payload=True,
        )
        results: list[RetrievedChunk] = []
        for point in response.points:
            if point.payload:
                results.append(
                    self._payload_to_chunk(
                        point.payload,
                        score=float(point.score or 0.0),
                        method="dense",
                    )
                )
        return results

    def get_chunks(
        self,
        user_id: int,
        source_id: str | None = None,
        limit: int = 1000,
    ) -> list[RetrievedChunk]:
        """Fetch stored chunks for a user (and optional source_id) ordered by chunk_index."""
        if not self._client.collection_exists(self.collection_name):
            return []

        records, _ = self._client.scroll(
            collection_name=self.collection_name,
            scroll_filter=self._build_filter(user_id=user_id, source_id=source_id),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        chunks = [
            self._payload_to_chunk(record.payload, score=0.0, method="stored")
            for record in records
            if record.payload
        ]
        chunks.sort(key=lambda c: (c.source_id, c.chunk_index))
        return chunks

    def get_representative_chunks(
        self,
        user_id: int,
        source_id: str | int | None = None,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        """Sample the first 3 intro chunks plus evenly spaced chunks across the source(s)."""
        if limit <= 0 or not self._client.collection_exists(self.collection_name):
            return []

        resolved_source = str(source_id) if source_id is not None else None
        scroll_filter = self._build_filter(user_id=user_id, source_id=resolved_source)

        all_chunks: list[RetrievedChunk] = []
        offset = None
        while len(all_chunks) < 2000:
            records, next_offset = self._client.scroll(
                collection_name=self.collection_name,
                scroll_filter=scroll_filter,
                limit=500,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                if record.payload:
                    all_chunks.append(
                        self._payload_to_chunk(
                            record.payload,
                            score=1.0,
                            method="representative",
                        )
                    )
            if next_offset is None or not records:
                break
            offset = next_offset

        if not all_chunks:
            return []

        all_chunks.sort(key=lambda c: (c.source_id, c.chunk_index))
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
        """Delete all Qdrant vectors owned by `user_id`."""
        if not self._client.collection_exists(self.collection_name):
            return
        self._client.delete(
            collection_name=self.collection_name,
            points_selector=FilterSelector(filter=self._build_filter(user_id=user_id)),
        )

