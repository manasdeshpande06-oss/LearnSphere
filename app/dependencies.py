"""Shared FastAPI dependency providers for vector store, embedder, reranker, cache, tracer, and LLM."""

from __future__ import annotations

from functools import lru_cache

from app.cache.query_cache import QueryCache
from app.config import LLMProvider, get_llm_provider
from app.observability.tracing import RAGTracer
from app.retrieval.embedder import Embedder
from app.retrieval.embedder import get_embedder as build_embedder
from app.retrieval.reranker import FlashRankReranker
from app.retrieval.vector_store import QdrantVectorStore


@lru_cache(maxsize=1)
def get_vector_store() -> QdrantVectorStore:
    """Return cached Qdrant vector store instance."""
    return QdrantVectorStore()


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Return cached configured embedder instance (local FastEmbed or Gemini)."""
    return build_embedder()


@lru_cache(maxsize=1)
def get_reranker() -> FlashRankReranker:
    """Return cached FlashRank reranker instance."""
    return FlashRankReranker()


@lru_cache(maxsize=1)
def get_query_cache() -> QueryCache:
    """Return cached in-memory TTL + LRU query cache."""
    return QueryCache(ttl_seconds=600.0, max_size=256)


@lru_cache(maxsize=1)
def get_tracer() -> RAGTracer:
    """Return cached Langfuse tracer (no-op when keys are unset)."""
    return RAGTracer()


def get_llm() -> LLMProvider:
    """Return configured provider-agnostic LLM client."""
    return get_llm_provider()
