"""Cross-encoder reranking using FlashRank with graceful offline fallback."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence

from app.retrieval.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)


class FlashRankReranker:
    """Reranks RRF candidates using `flashrank.Ranker`, falling back cleanly if offline."""

    def __init__(
        self,
        model_name: str = "ms-marco-MiniLM-L-12-v2",
        cache_dir: str | None = None,
        enabled: bool = True,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._enabled = enabled
        self._ranker = None
        self._unavailable = False

    def _get_ranker(self):
        if not self._enabled or self._unavailable:
            return None
        if self._ranker is not None:
            return self._ranker

        try:
            from flashrank import Ranker

            kwargs = {"model_name": self._model_name}
            resolved_cache_dir = self._cache_dir or os.getenv("FLASHRANK_CACHE_DIR")
            if resolved_cache_dir:
                kwargs["cache_dir"] = resolved_cache_dir
            self._ranker = Ranker(**kwargs)
            return self._ranker
        except Exception as exc:
            logger.warning("FlashRank unavailable (%s); falling back to RRF ranking.", exc)
            self._unavailable = True
            return None

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Rerank retrieved chunks against `query` and return the top `top_k` results."""
        if not chunks:
            return []

        ranker = self._get_ranker()
        if ranker is None:
            return [
                chunk.model_copy(update={"retrieval_method": "rrf_fallback"})
                for chunk in list(chunks)[:top_k]
            ]

        passages = [
            {
                "id": idx,
                "text": chunk.text,
                "meta": {"chunk_id": chunk.chunk_id},
            }
            for idx, chunk in enumerate(chunks)
        ]

        try:
            from flashrank import RerankRequest

            ranked = ranker.rerank(RerankRequest(query=query, passages=passages))
        except Exception as exc:
            logger.warning("FlashRank rerank failed (%s); falling back to RRF ranking.", exc)
            return [
                chunk.model_copy(update={"retrieval_method": "rrf_fallback"})
                for chunk in list(chunks)[:top_k]
            ]

        reranked_chunks: list[RetrievedChunk] = []
        for item in ranked[:top_k]:
            idx = int(item["id"])
            score = float(item.get("score", 0.0))
            reranked_chunks.append(
                chunks[idx].model_copy(
                    update={"score": score, "retrieval_method": "flashrank"}
                )
            )
        return reranked_chunks

