"""Stateful LangGraph RAG pipeline: Retrieve -> Grade Relevance -> Generate w/ Citations OR Refuse."""

from __future__ import annotations

import re
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.config import LLMProvider
from app.observability.tracing import RAGTracer
from app.retrieval.hybrid_search import HybridSearcher, tokenize_for_bm25
from app.retrieval.reranker import FlashRankReranker
from app.retrieval.vector_store import RetrievedChunk

FAST_PATH_SCORE_THRESHOLD = 0.5

QueryRoute = Literal["chitchat", "global_study", "followup_rewrite", "factual"]

REFUSAL_MESSAGE = (
    "I cannot answer this question based on your uploaded sources, because the retrieved "
    "segments do not contain relevant supporting evidence."
)

EMPTY_LIBRARY_STUDY_MESSAGE = (
    "I don't see any uploaded study materials for this selection yet. Please upload a PDF "
    "or add a YouTube lecture first, and I'll be happy to summarize it or create flashcards and quizzes."
)

_INLINE_CITATION_RE = re.compile(
    r"\s*\[[^\]\n]+?,\s*(?:p\.\s*\d+|\d{2}:\d{2}(?::\d{2})?)\]"
)

_CHITCHAT_RE = re.compile(
    r"^(?:"
    r"(?:hi|hello|hey|yo|sup|greetings)(?:\s+(?:there|everyone|learnsphere|assistant))?"
    r"|good\s+(?:morning|afternoon|evening)"
    r"|how\s+are\s+you(?:\s+doing)?"
    r"|thanks?(?:\s+you)?(?:\s+so\s+much)?"
    r"|thx|ty|bye|goodbye|see\s+you|ok(?:ay)?|cool|nice|got\s+it"
    r"|who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|how\s+can\s+you\s+help(?:\s+me)?|tell\s+me\s+about\s+yourself"
    r")[!.,?\s]*$",
    re.IGNORECASE,
)

_GLOBAL_STUDY_RE = re.compile(
    r"\b(?:summarize|summarise|summary|overview|tl;?dr|key\s+takeaways|main\s+points|highlights|study\s+guide|flashcards?|quiz\s+me|practice\s+questions?|test\s+me|mock\s+quiz)\b"
    r"|\bwhat\s+(?:is|are)\s+(?:this|the)\s+(?:pdf|document|doc|file|paper|notes|lecture|video|transcript|source)s?\s+about\b"
    r"|\b(?:explain|describe|outline|review)\s+(?:this|the|whole|entire)\s+(?:pdf|document|doc|file|paper|notes|lecture|video|transcript)\b"
    r"|\b(?:create|make|generate|give\s+me)\b.*\b(?:summary|study\s+guide|flashcards?|quiz|takeaways|key\s+concepts|practice\s+questions?)\b",
    re.IGNORECASE,
)

_FOLLOWUP_RE = re.compile(
    r"\b(?:that|it|this|they|them|those|these|the\s+second|the\s+first|the\s+last|above|previous"
    r"|simpler|more\s+simply|eli5|elaborate|expand\s+on|explain\s+more|in\s+detail"
    r"|give\s+an\s+example|for\s+example|why\s+does\s+that|how\s+does\s+that"
    r"|what\s+about|compare\s+that|clarify|rephrase)\b",
    re.IGNORECASE,
)


def route_query(
    query: str,
    chat_history: list[dict[str, Any]] | None = None,
) -> QueryRoute:
    """Deterministically route a query to chitchat, global_study, followup_rewrite, or factual."""
    cleaned = query.strip()
    if not cleaned:
        return "factual"

    if _CHITCHAT_RE.match(cleaned):
        return "chitchat"

    if _GLOBAL_STUDY_RE.search(cleaned):
        return "global_study"

    has_history = bool(
        chat_history
        and any(str(turn.get("content", "")).strip() for turn in chat_history)
    )
    if has_history and len(cleaned.split()) <= 16 and _FOLLOWUP_RE.search(cleaned):
        return "followup_rewrite"

    return "factual"


def build_chitchat_response(query: str) -> str:
    """Generate a fast, friendly reply for greetings, thanks, and capability questions."""
    lower = query.strip().lower()
    if any(tok in lower for tok in ("thank", "thx", "ty")):
        return (
            "You're welcome! Let me know if you want to explore another topic, "
            "summarize your notes, or try some practice questions."
        )
    if any(tok in lower for tok in ("bye", "goodbye", "see you")):
        return "Goodbye! Feel free to come back whenever you're ready to study."
    if any(phrase in lower for phrase in ("who are you", "what are you", "what can you do", "help", "about yourself")):
        return (
            "I'm LearnSphere AI, your grounded study assistant. Upload a PDF or YouTube lecture, "
            "and I can answer specific questions with source citations, summarize key takeaways, "
            "or generate flashcards and practice quizzes."
        )
    return (
        "Hello! I'm LearnSphere AI, your study assistant. Upload a PDF or add a YouTube lecture "
        "to ask questions, request a summary, or create flashcards and quizzes."
    )


def rewrite_followup_query(
    query: str,
    chat_history: list[dict[str, Any]],
    llm_provider: LLMProvider,
) -> str:
    """Rewrite a short/pronoun-dependent follow-up into a standalone search query using recent turns."""
    recent_turns = [
        turn for turn in chat_history[-6:] if str(turn.get("content", "")).strip()
    ]
    if not recent_turns:
        return query

    history_block = "\n".join(
        f"{str(turn.get('role', 'user')).capitalize()}: {str(turn.get('content', '')).strip()}"
        for turn in recent_turns[-4:]
    )
    prompt = (
        "Rewrite the follow-up question below into a single self-contained search query "
        "using the conversation history so it can be searched against study documents without "
        "pronouns like 'it', 'that', or 'this'. Return ONLY the rewritten query text.\n\n"
        f"Conversation History:\n{history_block}\n\n"
        f"Follow-up Question: {query}"
    )
    try:
        rewritten = llm_provider.generate_text(
            prompt=prompt,
            system_prompt=(
                "You rewrite conversational follow-up questions into standalone search queries. "
                "Preserve the user's intent and output only the rewritten question."
            ),
        )
    except Exception:
        return query
    cleaned = rewritten.strip().strip('"').strip("'")
    return cleaned or query


def build_global_study_prompts(
    query: str,
    chunks: list[RetrievedChunk],
    *,
    include_citations_schema: bool = True,
) -> tuple[str, str]:
    """Build task-aware prompts for summaries, study guides, quizzes, and flashcards."""
    lower = query.lower()
    if "flashcard" in lower:
        task_instruction = (
            "Create clean, well-structured flashcards (Front / Back pairs) covering the core "
            "concepts from the excerpts below."
        )
    elif any(k in lower for k in ("quiz", "practice question", "test me")):
        task_instruction = (
            "Create clear practice quiz questions with concise answer explanations based only "
            "on the excerpts below."
        )
    elif "study guide" in lower or "outline" in lower:
        task_instruction = (
            "Create a structured study guide with clear topic headings and bulleted key concepts "
            "from the excerpts below."
        )
    else:
        task_instruction = (
            "Provide a clear, comprehensive overview and bulleted key takeaways covering the main "
            "themes across the excerpts below."
        )

    context_block = "\n\n".join(
        f"Citation: {chunk.citation_label}\nContent: {chunk.text}"
        for chunk in chunks
    )
    if include_citations_schema:
        prompt = (
            f"Study Request: {query}\n\n"
            f"{task_instruction} Write clean, natural prose/bullets in `answer` with NO inline "
            "filenames, PDF names, timestamps, or `[..., p. X]` brackets inside the text body. "
            "Return the supporting citation labels in the structured `citations` field.\n\n"
            f"Representative Excerpts:\n{context_block}"
        )
        system_prompt = (
            "You are a grounded study assistant creating high-clarity study materials. "
            "Never invent facts outside the provided excerpts, keep `answer` free of inline "
            "filenames or bracketed citations, and copy exact supporting labels into `citations`."
        )
        return prompt, system_prompt

    prompt = (
        f"Study Request: {query}\n\n"
        f"{task_instruction} Write clean, natural prose/bullets with NO inline filenames, "
        "PDF names, timestamps, or `[..., p. X]` citation brackets anywhere in your response; "
        "source citations will be attached separately by the application.\n\n"
        f"Representative Excerpts:\n{context_block}"
    )
    system_prompt = (
        "You are a grounded study assistant creating high-clarity study materials. "
        "Never invent facts outside the provided excerpts, and write clean text with NO inline "
        "filenames, PDF names, or `[..., p. X]` brackets."
    )
    return prompt, system_prompt


def coerce_retrieved_chunks(raw_chunks: list[RetrievedChunk | dict[str, Any]]) -> list[RetrievedChunk]:
    """Normalize dict or RetrievedChunk items returned from vector store helpers."""
    normalized: list[RetrievedChunk] = []
    for item in raw_chunks:
        if isinstance(item, RetrievedChunk):
            normalized.append(item)
        else:
            normalized.append(RetrievedChunk.model_validate(item))
    return normalized


def strip_inline_citations(
    answer: str,
    valid_labels: list[str] | None = None,
) -> str:
    """Remove inline `[filename, p. X]` / `[video, MM:SS]` brackets from answer prose."""
    cleaned = answer
    for label in valid_labels or []:
        if label:
            cleaned = cleaned.replace(f" {label}", "").replace(label, "")
    cleaned = _INLINE_CITATION_RE.sub("", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    return cleaned.strip()


def build_rag_generation_prompts(
    query: str,
    chunks: list[RetrievedChunk],
    *,
    include_citations_schema: bool = True,
) -> tuple[str, str]:
    """Build grounded RAG prompt + system instruction forbidding inline filenames in prose."""
    context_block = "\n\n".join(
        f"Citation: {chunk.citation_label}\nContent: {chunk.text}"
        for chunk in chunks
    )
    if include_citations_schema:
        prompt = (
            f"Question: {query}\n\n"
            "Use ONLY the verified source excerpts below to write a clear, concise, natural answer. "
            "Do NOT include filenames, PDF names, timestamps, or `[..., p. X]` citation brackets "
            "inside the `answer` prose itself. Instead, return the exact supporting citation labels "
            "used in the structured `citations` field.\n\n"
            f"Verified Excerpts:\n{context_block}"
        )
        system_prompt = (
            "You are a grounded study assistant. Never invent facts or citations outside the "
            "provided excerpts. Write clean, natural prose in `answer` with NO inline filenames, "
            "PDF names, or bracketed citations, and copy exact supporting labels verbatim into `citations`."
        )
        return prompt, system_prompt

    prompt = (
        f"Question: {query}\n\n"
        "Use ONLY the verified source excerpts below to write a clear, concise, natural answer. "
        "Do NOT mention filenames, PDF names, timestamps, or `[..., p. X]` citation brackets "
        "anywhere in your response; source citations will be attached separately by the application.\n\n"
        f"Verified Excerpts:\n{context_block}"
    )
    system_prompt = (
        "You are a grounded study assistant. Never invent facts outside the provided excerpts. "
        "Write clean, natural prose with NO inline filenames, PDF names, or `[..., p. X]` brackets."
    )
    return prompt, system_prompt


def select_stream_citations(
    chunks: list[RetrievedChunk],
    answer: str,
    max_citations: int = 3,
) -> list[str]:
    """Select verified, deduplicated citation labels supporting a streamed answer."""
    if not chunks:
        return []

    answer_terms = {t for t in tokenize_for_bm25(answer) if len(t) > 2}
    scored_labels: list[tuple[int, int, str]] = []
    seen_labels: set[str] = set()

    for idx, chunk in enumerate(chunks):
        label = chunk.citation_label
        if label in seen_labels:
            continue
        seen_labels.add(label)
        chunk_terms = set(tokenize_for_bm25(chunk.text))
        overlap = len(answer_terms & chunk_terms) if answer_terms else 0
        scored_labels.append((overlap, -idx, label))

    matching = [label for overlap, _, label in sorted(scored_labels, reverse=True) if overlap > 0]
    if matching:
        return matching[:max_citations]
    return [chunks[0].citation_label]


class RelevanceGrade(BaseModel):
    """Structured relevance judgment produced by the `grade_relevance` node."""

    is_relevant: bool
    reason: str = Field(..., min_length=1)


class GroundedAnswer(BaseModel):
    """Structured RAG response with inline citations."""

    answer: str = Field(..., min_length=1)
    citations: list[str] = Field(default_factory=list)


class RAGState(TypedDict, total=False):
    """State passed across LangGraph nodes during a RAG query."""

    query: str
    user_id: int
    source_id: str | None
    retrieved_chunks: list[RetrievedChunk]
    is_relevant: bool
    answer: str
    citations: list[str]
    refused: bool
    prompt_tokens: int
    completion_tokens: int
    route: QueryRoute
    rewritten_query: str


class RAGWorkflow:
    """Compiled LangGraph workflow enforcing strict citation grounding and refusal."""

    def __init__(
        self,
        hybrid_searcher: HybridSearcher,
        reranker: FlashRankReranker,
        llm_provider: LLMProvider,
        candidate_k: int = 12,
        top_k: int = 5,
        min_flashrank_score: float = 0.01,
        tracer: RAGTracer | None = None,
    ) -> None:
        self.hybrid_searcher = hybrid_searcher
        self.reranker = reranker
        self.llm_provider = llm_provider
        self.candidate_k = candidate_k
        self.top_k = top_k
        self.min_flashrank_score = min_flashrank_score
        self.tracer = tracer or RAGTracer()
        self._graph = self._build_graph()

    def _retrieve_node(self, state: RAGState) -> dict:
        with self.tracer.span("retrieve", {"source_id": state.get("source_id")}):
            candidates = self.hybrid_searcher.search(
                user_id=state["user_id"],
                query=state["query"],
                top_k=self.candidate_k,
                source_id=state.get("source_id"),
            )
            reranked = self.reranker.rerank(
                query=state["query"],
                chunks=candidates,
                top_k=self.top_k,
            )
            return {"retrieved_chunks": reranked}

    def _consume_call_tokens(self, prompt: str, output_text: str) -> tuple[int, int]:
        usage = getattr(self.llm_provider, "last_usage", None)
        if usage is not None:
            return int(usage.prompt_tokens), int(usage.completion_tokens)
        return max(1, len(prompt) // 4), max(1, len(output_text) // 4)

    def _grade_relevance_node(self, state: RAGState) -> dict:
        with self.tracer.span("grade_relevance") as grade_span:
            chunks = state.get("retrieved_chunks") or []
            if not chunks:
                return {"is_relevant": False}

            top_chunk = chunks[0]
            if (
                top_chunk.retrieval_method == "flashrank"
                and top_chunk.score < self.min_flashrank_score
            ):
                return {"is_relevant": False}

            context_lines = [
                f"- {chunk.citation_label}: {chunk.text}"
                for chunk in chunks
            ]
            prompt = (
                "Determine whether the retrieved source excerpts contain concrete evidence "
                "needed to answer the user's question accurately.\n\n"
                f"Question: {state['query']}\n\n"
                "Retrieved Excerpts:\n"
                + "\n".join(context_lines)
            )
            grade = self.llm_provider.generate_structured(
                prompt=prompt,
                response_schema=RelevanceGrade,
                system_prompt=(
                    "You are a strict retrieval grader. Return is_relevant=true ONLY if the "
                    "excerpts directly contain facts that answer the question. Otherwise return false."
                ),
            )
            in_tok, out_tok = self._consume_call_tokens(prompt, grade.model_dump_json())
            grade_span.update(metadata={"prompt_tokens": in_tok, "completion_tokens": out_tok})
            return {
                "is_relevant": bool(grade.is_relevant),
                "prompt_tokens": state.get("prompt_tokens", 0) + in_tok,
                "completion_tokens": state.get("completion_tokens", 0) + out_tok,
            }

    @staticmethod
    def _route_after_grade(state: RAGState) -> str:
        return "generate" if state.get("is_relevant") else "refuse"

    def _refuse_node(self, state: RAGState) -> dict:
        with self.tracer.span("refuse"):
            return {
                "refused": True,
                "citations": [],
                "answer": REFUSAL_MESSAGE,
            }

    def _generate_node(self, state: RAGState) -> dict:
        with self.tracer.span("generate") as gen_span:
            chunks = state.get("retrieved_chunks") or []
            valid_labels = [chunk.citation_label for chunk in chunks]
            valid_label_set = set(valid_labels)

            prompt, system_prompt = build_rag_generation_prompts(
                state["query"], chunks, include_citations_schema=True
            )
            generated = self.llm_provider.generate_structured(
                prompt=prompt,
                response_schema=GroundedAnswer,
                system_prompt=system_prompt,
            )
            in_tok, out_tok = self._consume_call_tokens(prompt, generated.model_dump_json())
            gen_span.update(metadata={"prompt_tokens": in_tok, "completion_tokens": out_tok})

            # Keep only citations that belong to retrieved chunks.
            verified_citations: list[str] = []
            for label in generated.citations:
                if label in valid_label_set and label not in verified_citations:
                    verified_citations.append(label)

            if not verified_citations:
                for label in valid_labels:
                    if label in generated.answer and label not in verified_citations:
                        verified_citations.append(label)

            if not verified_citations and valid_labels:
                verified_citations.append(valid_labels[0])

            cleaned_answer = strip_inline_citations(generated.answer, valid_labels)
            if not cleaned_answer:
                cleaned_answer = generated.answer.strip()

            return {
                "refused": False,
                "answer": cleaned_answer,
                "citations": verified_citations,
                "prompt_tokens": state.get("prompt_tokens", 0) + in_tok,
                "completion_tokens": state.get("completion_tokens", 0) + out_tok,
            }

    def _build_graph(self):
        builder = StateGraph(RAGState)
        builder.add_node("retrieve", self._retrieve_node)
        builder.add_node("grade_relevance", self._grade_relevance_node)
        builder.add_node("generate", self._generate_node)
        builder.add_node("refuse", self._refuse_node)

        builder.add_edge(START, "retrieve")
        builder.add_edge("retrieve", "grade_relevance")
        builder.add_conditional_edges(
            "grade_relevance",
            self._route_after_grade,
            {"generate": "generate", "refuse": "refuse"},
        )
        builder.add_edge("generate", END)
        builder.add_edge("refuse", END)
        return builder.compile()

    def run(
        self,
        query: str,
        user_id: int,
        source_id: str | None = None,
        chat_history: list[dict[str, Any]] | None = None,
    ) -> RAGState:
        """Execute the 4-route Adaptive RAG pipeline for a user query."""
        route = route_query(query, chat_history)

        if route == "chitchat":
            return {
                "query": query,
                "user_id": user_id,
                "source_id": source_id,
                "retrieved_chunks": [],
                "is_relevant": True,
                "answer": build_chitchat_response(query),
                "citations": [],
                "refused": False,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "route": "chitchat",
                "rewritten_query": query,
            }

        if route == "global_study":
            with self.tracer.span("global_study_sample", {"source_id": source_id}):
                raw_samples = self.hybrid_searcher.vector_store.get_representative_chunks(
                    user_id=user_id,
                    source_id=source_id,
                    limit=12,
                )
                chunks = coerce_retrieved_chunks(raw_samples)

            if not chunks:
                return {
                    "query": query,
                    "user_id": user_id,
                    "source_id": source_id,
                    "retrieved_chunks": [],
                    "is_relevant": False,
                    "answer": EMPTY_LIBRARY_STUDY_MESSAGE,
                    "citations": [],
                    "refused": True,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "route": "global_study",
                    "rewritten_query": query,
                }

            with self.tracer.span("global_study_generate") as gen_span:
                valid_labels = [c.citation_label for c in chunks]
                valid_label_set = set(valid_labels)
                prompt, system_prompt = build_global_study_prompts(
                    query, chunks, include_citations_schema=True
                )
                generated = self.llm_provider.generate_structured(
                    prompt=prompt,
                    response_schema=GroundedAnswer,
                    system_prompt=system_prompt,
                )
                in_tok, out_tok = self._consume_call_tokens(prompt, generated.model_dump_json())
                gen_span.update(metadata={"prompt_tokens": in_tok, "completion_tokens": out_tok})

                verified_citations: list[str] = []
                for label in generated.citations:
                    if label in valid_label_set and label not in verified_citations:
                        verified_citations.append(label)
                if not verified_citations:
                    verified_citations = select_stream_citations(
                        chunks, generated.answer, max_citations=5
                    )
                cleaned_answer = strip_inline_citations(generated.answer, valid_labels)
                return {
                    "query": query,
                    "user_id": user_id,
                    "source_id": source_id,
                    "retrieved_chunks": chunks,
                    "is_relevant": True,
                    "answer": cleaned_answer or generated.answer.strip(),
                    "citations": verified_citations,
                    "refused": False,
                    "prompt_tokens": in_tok,
                    "completion_tokens": out_tok,
                    "route": "global_study",
                    "rewritten_query": query,
                }

        effective_query = query
        rewrite_in_tok = 0
        rewrite_out_tok = 0
        if route == "followup_rewrite" and chat_history:
            with self.tracer.span("followup_rewrite"):
                effective_query = rewrite_followup_query(query, chat_history, self.llm_provider)
                rewrite_in_tok, rewrite_out_tok = self._consume_call_tokens(query, effective_query)

        initial_state: RAGState = {
            "query": effective_query,
            "user_id": user_id,
            "source_id": source_id,
            "retrieved_chunks": [],
            "is_relevant": False,
            "answer": "",
            "citations": [],
            "refused": False,
            "prompt_tokens": rewrite_in_tok,
            "completion_tokens": rewrite_out_tok,
            "route": route,
            "rewritten_query": effective_query,
        }
        result = self._graph.invoke(initial_state)
        result["route"] = route
        result["rewritten_query"] = effective_query
        return result

