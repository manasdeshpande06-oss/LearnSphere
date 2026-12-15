"""Stateful LangGraph RAG pipeline: Retrieve -> Grade Relevance -> Generate w/ Citations OR Refuse."""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.config import LLMProvider
from app.observability.tracing import RAGTracer
from app.retrieval.hybrid_search import HybridSearcher
from app.retrieval.reranker import FlashRankReranker
from app.retrieval.vector_store import RetrievedChunk

REFUSAL_MESSAGE = (
    "I cannot answer this question based on your uploaded sources, because the retrieved "
    "segments do not contain relevant supporting evidence."
)


class RelevanceGrade(BaseModel):
    """Structured relevance judgment produced by the `grade_relevance` node."""

    is_relevant: bool
    reason: str = Field(..., min_length=1)


class GroundedAnswer(BaseModel):
    """Structured RAG response with inline citations."""

    answer: str = Field(..., min_length=1)
    citations: list[str] = Field(default_factory=list)


class RAGState(TypedDict):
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

            context_block = "\n\n".join(
                f"Citation: {chunk.citation_label}\nContent: {chunk.text}"
                for chunk in chunks
            )
            prompt = (
                f"Question: {state['query']}\n\n"
                "Use ONLY the verified source excerpts below to write a concise, accurate answer. "
                "Include the exact citation labels inline in your answer (for example: "
                f"{valid_labels[0]}), and list the exact citation labels used in `citations`.\n\n"
                f"Verified Excerpts:\n{context_block}"
            )
            generated = self.llm_provider.generate_structured(
                prompt=prompt,
                response_schema=GroundedAnswer,
                system_prompt=(
                    "You are a grounded study assistant. Never invent facts or citations outside "
                    "the provided excerpts. Every citation must match one of the exact provided "
                    "citation labels verbatim."
                ),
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

            return {
                "refused": False,
                "answer": generated.answer.strip(),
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
    ) -> RAGState:
        """Execute the stateful RAG graph for a user query."""
        initial_state: RAGState = {
            "query": query,
            "user_id": user_id,
            "source_id": source_id,
            "retrieved_chunks": [],
            "is_relevant": False,
            "answer": "",
            "citations": [],
            "refused": False,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
        return self._graph.invoke(initial_state)

