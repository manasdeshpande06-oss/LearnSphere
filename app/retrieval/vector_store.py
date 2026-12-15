"""Qdrant local/server vector store wrapper with strict user_id and source_id filtering."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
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
    ) -> None:
        cfg = settings or get_settings()
        self.collection_name = collection_name or cfg.qdrant_collection
        resolved_url = url if url is not None else cfg.qdrant_url
        resolved_api_key = api_key if api_key is not None else cfg.qdrant_api_key
        resolved_path = path if path is not None else cfg.qdrant_path

        if location is not None:
            self._client = QdrantClient(location=location)
        elif resolved_url:
            self._client = QdrantClient(url=resolved_url, api_key=resolved_api_key or None)
        else:
            self._client = QdrantClient(path=resolved_path)

    def _ensure_collection(self, vector_size: int) -> None:
        if not self._client.collection_exists(self.collection_name):
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )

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

