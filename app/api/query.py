"""Protected RAG Q&A routes (JSON and SSE streaming) with guardrails, caching, and tracing."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, StringConstraints

from app.auth.security import get_current_user
from app.cache.query_cache import QueryCache
from app.config import LLMProvider, estimate_query_cost_usd, get_settings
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

_TOKEN_SPLIT_RE = re.compile(r"\S+\s*")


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


def _sse_event(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def _chunk_text_for_stream(text: str, words_per_chunk: int = 3) -> list[str]:
    pieces = _TOKEN_SPLIT_RE.findall(text)
    if not pieces:
        return [text] if text else []
    return [
        "".join(pieces[i : i + words_per_chunk])
        for i in range(0, len(pieces), words_per_chunk)
    ]


def _execute_rag_query(
    *,
    validated_query: str,
    source_id: str | None,
    current_user: Users,
    vector_store: QdrantVectorStore,
    embedder: Embedder,
    reranker: FlashRankReranker,
    llm_provider: LLMProvider,
    query_cache: QueryCache,
    tracer: RAGTracer,
) -> QueryResponse:
    with tracer.trace_query(
        user_id=current_user.id,
        source_id=source_id,
        query=validated_query,
    ) as trace_span:
        cached: QueryResponse | None = query_cache.get(
            current_user.id, source_id, validated_query
        )
        if cached is not None:
            tracer.record_outcome(
                trace_span,
                refused=cached.refused,
                cache_hit=True,
                citation_count=len(cached.citations),
                prompt_tokens=0,
                completion_tokens=0,
                estimated_cost_usd=0.0,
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
            source_id=source_id,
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
        query_cache.set(current_user.id, source_id, validated_query, response)
        settings = get_settings()
        prompt_tokens = int(state.get("prompt_tokens", 0))
        completion_tokens = int(state.get("completion_tokens", 0))
        estimated_cost = estimate_query_cost_usd(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            input_rate_per_1m=settings.llm_input_cost_per_1m,
            output_rate_per_1m=settings.llm_output_cost_per_1m,
        )
        tracer.record_outcome(
            trace_span,
            refused=response.refused,
            cache_hit=False,
            citation_count=len(response.citations),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=estimated_cost,
        )
        return response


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

    return _execute_rag_query(
        validated_query=validated_query,
        source_id=payload.source_id,
        current_user=current_user,
        vector_store=vector_store,
        embedder=embedder,
        reranker=reranker,
        llm_provider=llm_provider,
        query_cache=query_cache,
        tracer=tracer,
    )


@router.post("/query/stream")
async def query_rag_stream(
    payload: QueryRequest,
    current_user: Users = Depends(get_current_user),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    embedder: Embedder = Depends(get_embedder),
    reranker: FlashRankReranker = Depends(get_reranker),
    llm_provider: LLMProvider = Depends(get_llm),
    query_cache: QueryCache = Depends(get_query_cache),
    tracer: RAGTracer = Depends(get_tracer),
) -> StreamingResponse:
    """Stream grounded RAG answer chunks and final citation metadata over SSE."""
    try:
        validated_query = validate_query_input(payload.query)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    async def event_stream():
        try:
            response = await asyncio.to_thread(
                _execute_rag_query,
                validated_query=validated_query,
                source_id=payload.source_id,
                current_user=current_user,
                vector_store=vector_store,
                embedder=embedder,
                reranker=reranker,
                llm_provider=llm_provider,
                query_cache=query_cache,
                tracer=tracer,
            )
            for chunk in _chunk_text_for_stream(response.answer):
                yield _sse_event({"type": "token", "content": chunk})
                await asyncio.sleep(0)

            yield _sse_event(
                {
                    "type": "done",
                    "citations": response.citations,
                    "refused": response.refused,
                    "cache_hit": response.cache_hit,
                }
            )
        except Exception as exc:
            yield _sse_event({"type": "error", "detail": str(exc)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
