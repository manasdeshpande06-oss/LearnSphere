"""Protected RAG Q&A route with input guardrails, TTL query caching, and tracing."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, StringConstraints

from app.auth.security import get_current_user
from app.cache.query_cache import QueryCache
from app.config import LLMProvider
from app.db.models import Users
from app.dependencies import (
    get_embedder,
    get_llm,
    get_query_cache,
    get_reranker,
    get_tracer,
    get_vector_store,
)
from app.guardrails.input_guard import validate_query_input
from app.observability.tracing import RAGTracer
from app.retrieval.embedder import Embedder
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.reranker import FlashRankReranker
from app.retrieval.vector_store import QdrantVectorStore
from app.workflows.rag_graph import RAGWorkflow

router = APIRouter(tags=["query"])


class QueryRequest(BaseModel):
    """RAG question payload."""

    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    source_id: str | None = None


class ChunkUsedResponse(BaseModel):
    """Retrieved source chunk metadata surfaced alongside the answer."""

    chunk_id: str
    source_id: str
    source_name: str
    citation_label: str
    score: float
    text: str


class QueryResponse(BaseModel):
    """Grounded RAG response with verified inline citations, refusal flag, and cache status."""

    answer: str
    citations: list[str]
    refused: bool
    chunks_used: list[ChunkUsedResponse]
    cache_hit: bool = False


@router.post("/query", response_model=QueryResponse)
def query_rag(
    payload: QueryRequest,
    current_user: Users = Depends(get_current_user),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    embedder: Embedder = Depends(get_embedder),
    reranker: FlashRankReranker = Depends(get_reranker),
    llm_provider: LLMProvider = Depends(get_llm),
    query_cache: QueryCache = Depends(get_query_cache),
    tracer: RAGTracer = Depends(get_tracer),
) -> QueryResponse:
    """Validate input, check TTL cache, run LangGraph RAG with tracing, and cache result."""
    try:
        validated_query = validate_query_input(payload.query)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    with tracer.trace_query(
        user_id=current_user.id,
        source_id=payload.source_id,
        query=validated_query,
    ) as trace_span:
        cached: QueryResponse | None = query_cache.get(
            current_user.id, payload.source_id, validated_query
        )
        if cached is not None:
            tracer.record_outcome(
                trace_span,
                refused=cached.refused,
                cache_hit=True,
                citation_count=len(cached.citations),
            )
            return cached.model_copy(update={"cache_hit": True})

        workflow = RAGWorkflow(
            hybrid_searcher=HybridSearcher(vector_store=vector_store, embedder=embedder),
            reranker=reranker,
            llm_provider=llm_provider,
            tracer=tracer,
        )
        state = workflow.run(
            query=validated_query,
            user_id=current_user.id,
            source_id=payload.source_id,
        )
        chunks_used = [
            ChunkUsedResponse(
                chunk_id=chunk.chunk_id,
                source_id=chunk.source_id,
                source_name=chunk.source_name,
                citation_label=chunk.citation_label,
                score=chunk.score,
                text=chunk.text,
            )
            for chunk in state.get("retrieved_chunks", [])
        ]
        response = QueryResponse(
            answer=state["answer"],
            citations=state["citations"],
            refused=state["refused"],
            chunks_used=chunks_used,
            cache_hit=False,
        )
        query_cache.set(current_user.id, payload.source_id, validated_query, response)
        tracer.record_outcome(
            trace_span,
            refused=response.refused,
            cache_hit=False,
            citation_count=len(response.citations),
        )
        return response
