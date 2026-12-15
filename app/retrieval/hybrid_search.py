"""Hybrid search combining Qdrant dense vector retrieval and rank-bm25 via Reciprocal Rank Fusion."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from rank_bm25 import BM25Okapi

from app.retrieval.embedder import Embedder
from app.retrieval.vector_store import QdrantVectorStore, RetrievedChunk

_WORD_RE = re.compile(r"[a-z0-9]+")


def tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 lexical scoring."""
    return _WORD_RE.findall(text.lower())


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedChunk]],
    k: int = 60,
    top_k: int = 10,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked chunk lists using Reciprocal Rank Fusion: sum(1 / (k + rank))."""
    scores: dict[str, float] = defaultdict(float)
    best_chunks: dict[str, RetrievedChunk] = {}

    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            scores[chunk.chunk_id] += 1.0 / (k + rank)
            if chunk.chunk_id not in best_chunks:
                best_chunks[chunk.chunk_id] = chunk

    ordered_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_k]
    fused: list[RetrievedChunk] = []
    for cid in ordered_ids:
        fused.append(
            best_chunks[cid].model_copy(
                update={"score": scores[cid], "retrieval_method": "hybrid_rrf"}
            )
        )
    return fused


class HybridSearcher:
    """Combines dense Qdrant vector search with BM25 lexical matching using RRF."""

    def __init__(
        self,
        vector_store: QdrantVectorStore,
        embedder: Embedder,
        rrf_k: int = 60,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.rrf_k = rrf_k

    def bm25_search(
        self,
        query: str,
        corpus_chunks: Sequence[RetrievedChunk],
        top_k: int = 20,
    ) -> list[RetrievedChunk]:
        """Rank candidate chunks lexically using BM25Okapi."""
        if not corpus_chunks:
            return []
        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        tokenized_corpus = [tokenize_for_bm25(c.text) for c in corpus_chunks]
        bm25 = BM25Okapi(tokenized_corpus)
        raw_scores = bm25.get_scores(query_tokens)

        scored: list[tuple[float, RetrievedChunk]] = []
        for chunk, score in zip(corpus_chunks, raw_scores, strict=True):
            if float(score) > 0.0:
                scored.append(
                    (
                        float(score),
                        chunk.model_copy(update={"score": float(score), "retrieval_method": "bm25"}),
                    )
                )
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:top_k]]

    def search(
        self,
        user_id: int,
        query: str,
        top_k: int = 10,
        source_id: str | None = None,
        candidate_chunks: Sequence[RetrievedChunk] | None = None,
    ) -> list[RetrievedChunk]:
        """Execute dense + BM25 search concurrently and fuse rankings with RRF."""
        candidate_limit = max(top_k * 2, 20)

        def _run_dense() -> list[RetrievedChunk]:
            query_embedding = self.embedder.embed_query(query)
            return self.vector_store.search_dense(
                user_id=user_id,
                query_embedding=query_embedding,
                top_k=candidate_limit,
                source_id=source_id,
            )

        def _run_bm25() -> list[RetrievedChunk]:
            corpus = (
                list(candidate_chunks)
                if candidate_chunks is not None
                else self.vector_store.get_chunks(user_id=user_id, source_id=source_id)
            )
            return self.bm25_search(query=query, corpus_chunks=corpus, top_k=candidate_limit)

        with ThreadPoolExecutor(max_workers=2) as executor:
            dense_future = executor.submit(_run_dense)
            bm25_future = executor.submit(_run_bm25)
            dense_hits = dense_future.result()
            bm25_hits = bm25_future.result()

        return reciprocal_rank_fusion(
            ranked_lists=[dense_hits, bm25_hits],
            k=self.rrf_k,
            top_k=top_k,
        )

