"""Protected RAG Q&A routes (JSON and SSE streaming) with guardrails, caching, and tracing."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy.orm import Session, sessionmaker

from app.auth.rate_limit import rate_limit_by_user
from app.auth.security import get_current_user
from app.cache.query_cache import QueryCache
from app.config import LLMProvider, estimate_query_cost_usd, get_settings
from app.db.database import get_db
from app.db.models import ChatMessages, Users
from app.dependencies import (
    get_embedder,
    get_llm,
    get_query_cache,
    get_reranker,
    get_tracer,
    get_vector_store,
)
from app.exceptions import LLMServiceError
from app.guardrails.input_guard import validate_query_input
from app.observability.tracing import RAGTracer
from app.retrieval.embedder import Embedder
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.reranker import FlashRankReranker
from app.retrieval.vector_store import QdrantVectorStore, RetrievedChunk
from app.workflows.rag_graph import (
    EMPTY_LIBRARY_STUDY_MESSAGE,
    FAST_PATH_SCORE_THRESHOLD,
    GroundedAnswer,
    RAGWorkflow,
    build_chitchat_response,
    build_global_study_prompts,
    build_rag_generation_prompts,
    coerce_retrieved_chunks,
    rewrite_followup_query,
    route_query,
    select_stream_citations,
    strip_inline_citations,
)

router = APIRouter(tags=["query"])
logger = logging.getLogger(__name__)

_TOKEN_SPLIT_RE = re.compile(r"\S+\s*")


class ChatTurnInput(BaseModel):
    """Single bounded conversation turn accepted in optional `chat_history`."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class QueryRequest(BaseModel):
    """RAG question payload."""

    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    source_id: str | None = None
    chat_history: list[ChatTurnInput] | None = Field(default=None, max_length=10)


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


def _chunks_to_response(chunks: list[RetrievedChunk]) -> list[ChunkUsedResponse]:
    return [
        ChunkUsedResponse(
            chunk_id=chunk.chunk_id,
            source_id=chunk.source_id,
            source_name=chunk.source_name,
            citation_label=chunk.citation_label,
            score=chunk.score,
            text=chunk.text,
        )
        for chunk in chunks
    ]


def _load_recent_chat_history(
    db: Session,
    user_id: int,
    source_id: str | None,
    limit: int = 4,
) -> list[dict[str, str]]:
    """Fetch the most recent chat turns for a user/source in chronological order."""
    query = db.query(ChatMessages).filter(ChatMessages.user_id == user_id)
    if source_id is not None:
        query = query.filter(ChatMessages.source_id == source_id)
    else:
        query = query.filter(ChatMessages.source_id.is_(None))
    rows = query.order_by(ChatMessages.id.desc()).limit(limit).all()
    rows.reverse()
    return [{"role": row.role, "content": row.content} for row in rows]


def _save_chat_turn(
    db_bind: Any,
    user_id: int,
    source_id: str | None,
    user_query: str,
    assistant_answer: str,
) -> None:
    """Persist user + assistant messages in SQLite for subsequent follow-up routing."""
    if db_bind is None:
        return
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=db_bind)
    session = SessionLocal()
    try:
        session.add_all(
            [
                ChatMessages(
                    user_id=user_id,
                    source_id=source_id,
                    role="user",
                    content=user_query,
                ),
                ChatMessages(
                    user_id=user_id,
                    source_id=source_id,
                    role="assistant",
                    content=assistant_answer,
                ),
            ]
        )
        session.commit()
    except Exception:
        session.rollback()
        logger.exception("Failed to persist chat turn for user %s", user_id)
    finally:
        session.close()


def _execute_rag_query(
    *,
    validated_query: str,
    source_id: str | None,
    chat_history: list[dict[str, str]] | None = None,
    current_user: Users,
    vector_store: QdrantVectorStore,
    embedder: Embedder,
    reranker: FlashRankReranker,
    llm_provider: LLMProvider,
    query_cache: QueryCache,
    tracer: RAGTracer,
) -> QueryResponse:
    route = route_query(validated_query, chat_history)
    use_cache = route != "followup_rewrite"

    with tracer.trace_query(
        user_id=current_user.id,
        source_id=source_id,
        query=validated_query,
    ) as trace_span:
        if use_cache:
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
            chat_history=chat_history,
        )
        chunks_used = _chunks_to_response(state.get("retrieved_chunks", []))
        response = QueryResponse(
            answer=state["answer"],
            citations=state["citations"],
            refused=state["refused"],
            chunks_used=chunks_used,
            cache_hit=False,
        )
        if use_cache:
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


@router.post(
    "/query",
    response_model=QueryResponse,
    dependencies=[Depends(rate_limit_by_user("query", lambda s: s.rate_limit_query_per_min, 60.0))],
)
def query_rag(
    payload: QueryRequest,
    current_user: Users = Depends(get_current_user),
    db: Session = Depends(get_db),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    embedder: Embedder = Depends(get_embedder),
    reranker: FlashRankReranker = Depends(get_reranker),
    llm_provider: LLMProvider = Depends(get_llm),
    query_cache: QueryCache = Depends(get_query_cache),
    tracer: RAGTracer = Depends(get_tracer),
) -> QueryResponse:
    """Validate input, route intent, check TTL cache, run RAG with tracing, and save history."""
    try:
        validated_query = validate_query_input(payload.query)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    chat_history = (
        [{"role": t.role, "content": t.content} for t in payload.chat_history]
        if payload.chat_history is not None
        else _load_recent_chat_history(db, current_user.id, payload.source_id, limit=4)
    )
    route = route_query(validated_query, chat_history)
    response = _execute_rag_query(
        validated_query=validated_query,
        source_id=payload.source_id,
        chat_history=chat_history,
        current_user=current_user,
        vector_store=vector_store,
        embedder=embedder,
        reranker=reranker,
        llm_provider=llm_provider,
        query_cache=query_cache,
        tracer=tracer,
    )
    if route != "chitchat" and not response.refused:
        _save_chat_turn(
            db.get_bind(),
            current_user.id,
            payload.source_id,
            validated_query,
            response.answer,
        )
    return response


@router.post(
    "/query/stream",
    dependencies=[Depends(rate_limit_by_user("query", lambda s: s.rate_limit_query_per_min, 60.0))],
)
async def query_rag_stream(
    payload: QueryRequest,
    current_user: Users = Depends(get_current_user),
    db: Session = Depends(get_db),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    embedder: Embedder = Depends(get_embedder),
    reranker: FlashRankReranker = Depends(get_reranker),
    llm_provider: LLMProvider = Depends(get_llm),
    query_cache: QueryCache = Depends(get_query_cache),
    tracer: RAGTracer = Depends(get_tracer),
) -> StreamingResponse:
    """Stream adaptive 4-route RAG answer chunks and final citation metadata over SSE."""
    try:
        validated_query = validate_query_input(payload.query)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    chat_history = (
        [{"role": t.role, "content": t.content} for t in payload.chat_history]
        if payload.chat_history is not None
        else _load_recent_chat_history(db, current_user.id, payload.source_id, limit=4)
    )
    db_bind = db.get_bind()

    async def event_stream():
        try:
            route = route_query(validated_query, chat_history)
            use_cache = route != "followup_rewrite"
            settings = get_settings()

            with tracer.trace_query(
                user_id=current_user.id,
                source_id=payload.source_id,
                query=validated_query,
            ) as trace_span:
                if route != "chitchat":
                    yield _sse_event({"type": "status", "content": "Searching documents..."})
                    await asyncio.sleep(0)

                if use_cache:
                    cached: QueryResponse | None = query_cache.get(
                        current_user.id, payload.source_id, validated_query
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
                        for chunk in _chunk_text_for_stream(cached.answer):
                            yield _sse_event({"type": "token", "content": chunk})
                            await asyncio.sleep(0)
                        yield _sse_event(
                            {
                                "type": "done",
                                "citations": cached.citations,
                                "refused": cached.refused,
                                "cache_hit": True,
                            }
                        )
                        return

                if route == "chitchat":
                    reply = build_chitchat_response(validated_query)
                    response = QueryResponse(
                        answer=reply,
                        citations=[],
                        refused=False,
                        chunks_used=[],
                        cache_hit=False,
                    )
                    query_cache.set(current_user.id, payload.source_id, validated_query, response)
                    tracer.record_outcome(
                        trace_span,
                        refused=False,
                        cache_hit=False,
                        citation_count=0,
                        prompt_tokens=0,
                        completion_tokens=0,
                        estimated_cost_usd=0.0,
                    )
                    for chunk in _chunk_text_for_stream(reply):
                        yield _sse_event({"type": "token", "content": chunk})
                        await asyncio.sleep(0)
                    yield _sse_event(
                        {
                            "type": "done",
                            "citations": [],
                            "refused": False,
                            "cache_hit": False,
                        }
                    )
                    return

                workflow = RAGWorkflow(
                    hybrid_searcher=HybridSearcher(vector_store=vector_store, embedder=embedder),
                    reranker=reranker,
                    llm_provider=llm_provider,
                    tracer=tracer,
                )

                chunks: list[RetrievedChunk] = []
                chunks_used: list[ChunkUsedResponse] = []
                grade_prompt_tok = 0
                grade_comp_tok = 0
                effective_query = validated_query

                if route == "global_study":
                    with tracer.span("global_study_sample", {"source_id": payload.source_id}):
                        raw_samples = await asyncio.to_thread(
                            vector_store.get_representative_chunks,
                            user_id=current_user.id,
                            source_id=payload.source_id,
                            limit=12,
                        )
                        chunks = coerce_retrieved_chunks(raw_samples)
                    chunks_used = _chunks_to_response(chunks)
                    if not chunks:
                        empty_msg = EMPTY_LIBRARY_STUDY_MESSAGE
                        response = QueryResponse(
                            answer=empty_msg,
                            citations=[],
                            refused=True,
                            chunks_used=[],
                            cache_hit=False,
                        )
                        query_cache.set(current_user.id, payload.source_id, validated_query, response)
                        tracer.record_outcome(
                            trace_span,
                            refused=True,
                            cache_hit=False,
                            citation_count=0,
                            prompt_tokens=0,
                            completion_tokens=0,
                            estimated_cost_usd=0.0,
                        )
                        for chunk in _chunk_text_for_stream(empty_msg):
                            yield _sse_event({"type": "token", "content": chunk})
                            await asyncio.sleep(0)
                        yield _sse_event(
                            {
                                "type": "done",
                                "citations": [],
                                "refused": True,
                                "cache_hit": False,
                            }
                        )
                        return
                else:
                    if route == "followup_rewrite" and chat_history:
                        with tracer.span("followup_rewrite"):
                            effective_query = await asyncio.to_thread(
                                rewrite_followup_query,
                                validated_query,
                                chat_history,
                                llm_provider,
                            )
                            grade_prompt_tok += max(1, len(validated_query) // 4)
                            grade_comp_tok += max(1, len(effective_query) // 4)

                    retrieve_out = await asyncio.to_thread(
                        workflow._retrieve_node,
                        {
                            "query": effective_query,
                            "user_id": current_user.id,
                            "source_id": payload.source_id,
                        },
                    )
                    chunks = retrieve_out.get("retrieved_chunks") or []
                    chunks_used = _chunks_to_response(chunks)

                    if not chunks:
                        is_relevant = False
                    elif (
                        chunks[0].retrieval_method == "flashrank"
                        and chunks[0].score < workflow.min_flashrank_score
                    ):
                        is_relevant = False
                    elif chunks[0].score >= FAST_PATH_SCORE_THRESHOLD:
                        # High-confidence rerank score skips the extra relevance-grading LLM call.
                        is_relevant = True
                    else:
                        grade_out = await asyncio.to_thread(
                            workflow._grade_relevance_node,
                            {
                                "query": effective_query,
                                "user_id": current_user.id,
                                "source_id": payload.source_id,
                                "retrieved_chunks": chunks,
                                "prompt_tokens": 0,
                                "completion_tokens": 0,
                            },
                        )
                        is_relevant = bool(grade_out.get("is_relevant"))
                        grade_prompt_tok += int(grade_out.get("prompt_tokens", 0))
                        grade_comp_tok += int(grade_out.get("completion_tokens", 0))

                    if not is_relevant:
                        refuse_out = await asyncio.to_thread(
                            workflow._refuse_node, {"query": effective_query}
                        )
                        refusal_answer = refuse_out["answer"]
                        response = QueryResponse(
                            answer=refusal_answer,
                            citations=[],
                            refused=True,
                            chunks_used=chunks_used,
                            cache_hit=False,
                        )
                        if use_cache:
                            query_cache.set(
                                current_user.id, payload.source_id, validated_query, response
                            )
                        estimated_cost = estimate_query_cost_usd(
                            prompt_tokens=grade_prompt_tok,
                            completion_tokens=grade_comp_tok,
                            input_rate_per_1m=settings.llm_input_cost_per_1m,
                            output_rate_per_1m=settings.llm_output_cost_per_1m,
                        )
                        tracer.record_outcome(
                            trace_span,
                            refused=True,
                            cache_hit=False,
                            citation_count=0,
                            prompt_tokens=grade_prompt_tok,
                            completion_tokens=grade_comp_tok,
                            estimated_cost_usd=estimated_cost,
                        )
                        for chunk in _chunk_text_for_stream(refusal_answer):
                            yield _sse_event({"type": "token", "content": chunk})
                            await asyncio.sleep(0)
                        yield _sse_event(
                            {
                                "type": "done",
                                "citations": [],
                                "refused": True,
                                "cache_hit": False,
                            }
                        )
                        return

                stream_fn = getattr(llm_provider, "generate_text_stream", None)
                gen_prompt_tok = 0
                gen_comp_tok = 0
                max_citations = 5 if route == "global_study" else 3
                if callable(stream_fn):
                    if route == "global_study":
                        prompt, system_prompt = build_global_study_prompts(
                            validated_query, chunks, include_citations_schema=False
                        )
                    else:
                        prompt, system_prompt = build_rag_generation_prompts(
                            effective_query, chunks, include_citations_schema=False
                        )
                    loop = asyncio.get_running_loop()
                    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

                    def _produce_tokens() -> None:
                        try:
                            for token_piece in stream_fn(
                                prompt=prompt, system_prompt=system_prompt
                            ):
                                if token_piece:
                                    loop.call_soon_threadsafe(
                                        queue.put_nowait, ("token", token_piece)
                                    )
                            usage = getattr(llm_provider, "last_usage", None)
                            loop.call_soon_threadsafe(queue.put_nowait, ("end", usage))
                        except Exception as exc:  # pragma: no cover - forwarded below
                            loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))

                    with tracer.span("generate") as gen_span:
                        producer_task = asyncio.create_task(asyncio.to_thread(_produce_tokens))
                        raw_parts: list[str] = []
                        stream_usage = None
                        try:
                            while True:
                                kind, item = await queue.get()
                                if kind == "token":
                                    raw_parts.append(item)
                                    yield _sse_event({"type": "token", "content": item})
                                elif kind == "error":
                                    raise item
                                elif kind == "end":
                                    stream_usage = item
                                    break
                        finally:
                            await producer_task

                        raw_answer = "".join(raw_parts)
                        valid_labels = [c.citation_label for c in chunks]
                        final_answer = (
                            strip_inline_citations(raw_answer, valid_labels)
                            or raw_answer.strip()
                        )
                        citations = select_stream_citations(
                            chunks, final_answer, max_citations=max_citations
                        )
                        if stream_usage is not None:
                            gen_prompt_tok = int(stream_usage.prompt_tokens)
                            gen_comp_tok = int(stream_usage.completion_tokens)
                        else:
                            gen_prompt_tok = max(1, len(prompt) // 4)
                            gen_comp_tok = max(1, len(final_answer) // 4)
                        gen_span.update(
                            metadata={
                                "prompt_tokens": gen_prompt_tok,
                                "completion_tokens": gen_comp_tok,
                            }
                        )
                else:
                    if route == "global_study":
                        prompt, system_prompt = build_global_study_prompts(
                            validated_query, chunks, include_citations_schema=True
                        )
                        generated = await asyncio.to_thread(
                            llm_provider.generate_structured,
                            prompt=prompt,
                            response_schema=GroundedAnswer,
                            system_prompt=system_prompt,
                        )
                        valid_labels = [c.citation_label for c in chunks]
                        valid_label_set = set(valid_labels)
                        citations = [
                            label
                            for label in dict.fromkeys(generated.citations)
                            if label in valid_label_set
                        ] or select_stream_citations(
                            chunks, generated.answer, max_citations=max_citations
                        )
                        final_answer = (
                            strip_inline_citations(generated.answer, valid_labels)
                            or generated.answer.strip()
                        )
                        gen_prompt_tok = max(1, len(prompt) // 4)
                        gen_comp_tok = max(1, len(final_answer) // 4)
                    else:
                        gen_out = await asyncio.to_thread(
                            workflow._generate_node,
                            {
                                "query": effective_query,
                                "user_id": current_user.id,
                                "source_id": payload.source_id,
                                "retrieved_chunks": chunks,
                                "prompt_tokens": 0,
                                "completion_tokens": 0,
                            },
                        )
                        final_answer = gen_out["answer"]
                        citations = gen_out["citations"]
                        gen_prompt_tok = int(gen_out.get("prompt_tokens", 0))
                        gen_comp_tok = int(gen_out.get("completion_tokens", 0))
                    for chunk in _chunk_text_for_stream(final_answer):
                        yield _sse_event({"type": "token", "content": chunk})
                        await asyncio.sleep(0)

                total_prompt_tok = grade_prompt_tok + gen_prompt_tok
                total_comp_tok = grade_comp_tok + gen_comp_tok
                response = QueryResponse(
                    answer=final_answer,
                    citations=citations,
                    refused=False,
                    chunks_used=chunks_used,
                    cache_hit=False,
                )
                if use_cache:
                    query_cache.set(
                        current_user.id, payload.source_id, validated_query, response
                    )
                estimated_cost = estimate_query_cost_usd(
                    prompt_tokens=total_prompt_tok,
                    completion_tokens=total_comp_tok,
                    input_rate_per_1m=settings.llm_input_cost_per_1m,
                    output_rate_per_1m=settings.llm_output_cost_per_1m,
                )
                tracer.record_outcome(
                    trace_span,
                    refused=False,
                    cache_hit=False,
                    citation_count=len(citations),
                    prompt_tokens=total_prompt_tok,
                    completion_tokens=total_comp_tok,
                    estimated_cost_usd=estimated_cost,
                )
                await asyncio.to_thread(
                    _save_chat_turn,
                    db_bind,
                    current_user.id,
                    payload.source_id,
                    validated_query,
                    final_answer,
                )
                yield _sse_event(
                    {
                        "type": "done",
                        "citations": citations,
                        "refused": False,
                        "cache_hit": False,
                    }
                )
        except LLMServiceError:
            logger.exception("Streaming LLM service error for user %s", current_user.id)
            yield _sse_event(
                {
                    "type": "error",
                    "detail": "The AI service is busy or unavailable, please retry.",
                }
            )
        except Exception:
            logger.exception("Unhandled streaming error for user %s", current_user.id)
            yield _sse_event(
                {
                    "type": "error",
                    "detail": "An unexpected error occurred while generating the answer. Please retry.",
                }
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
