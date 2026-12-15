"""Pytest unit tests for RRF hybrid search, reranking, LangGraph refusal, and SQL recall persistence."""

from __future__ import annotations

import math

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.database import init_db
from app.db.models import Documents, QuizAttempts, Users, WeakTopics
from app.ingestion.schemas import DocumentChunk
from app.retrieval.hybrid_search import HybridSearcher, reciprocal_rank_fusion, tokenize_for_bm25
from app.retrieval.reranker import FlashRankReranker
from app.retrieval.vector_store import QdrantVectorStore, RetrievedChunk
from app.workflows.rag_graph import GroundedAnswer, RAGWorkflow, RelevanceGrade
from app.workflows.recall_generator import RecallGradeResult, grade_recall_answer


class KeywordHashEmbedder:
    """Deterministic offline embedder for retrieval unit tests."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in tokenize_for_bm25(text):
            vec[hash(tok) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def embed_texts(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class StubLLMProvider:
    """Stub LLM provider for testing LangGraph routing and Active Recall grading."""

    def __init__(self, relevant: bool = True) -> None:
        self.relevant = relevant

    def generate_text(self, prompt: str, system_prompt: str | None = None) -> str:
        return "Stub answer"

    def generate_structured(self, prompt: str, response_schema, system_prompt: str | None = None):
        if response_schema is RelevanceGrade:
            return RelevanceGrade(is_relevant=self.relevant, reason="Test relevance grade")
        if response_schema is GroundedAnswer:
            return GroundedAnswer(
                answer="RRF fuses dense and BM25 rankings [ml_notes.pdf, p. 3].",
                citations=["[ml_notes.pdf, p. 3]", "[hallucinated.pdf, p. 99]"],
            )
        if response_schema is RecallGradeResult:
            return RecallGradeResult(
                is_correct=False,
                score=0.25,
                feedback="Missed the k=60 smoothing constant.",
                topic="Reciprocal Rank Fusion",
                citation_label="[ml_notes.pdf, p. 3]",
            )
        raise ValueError(f"Unexpected schema {response_schema}")


def test_reciprocal_rank_fusion_combines_dense_and_bm25_scores() -> None:
    c1 = RetrievedChunk(
        chunk_id="c1",
        user_id=1,
        source_id="s1",
        source_name="notes.pdf",
        source_type="pdf",
        chunk_index=0,
        text="Reciprocal rank fusion",
        token_count=3,
        page_number=1,
        citation_label="[notes.pdf, p. 1]",
    )
    c2 = c1.model_copy(update={"chunk_id": "c2", "chunk_index": 1, "text": "BM25 ranking"})
    c3 = c1.model_copy(update={"chunk_id": "c3", "chunk_index": 2, "text": "Dense vector"})

    fused = reciprocal_rank_fusion([[c2, c1], [c1, c3]], k=60, top_k=3)
    # c1 appears in both lists (ranks 2 and 1), so its RRF sum is highest.
    assert fused[0].chunk_id == "c1"
    assert fused[0].retrieval_method == "hybrid_rrf"
    assert math.isclose(fused[0].score, (1 / 62) + (1 / 61), rel_tol=1e-6)


def test_hybrid_search_user_isolation_and_rerank_fallback() -> None:
    store = QdrantVectorStore(location=":memory:", collection_name="test_hybrid")
    embedder = KeywordHashEmbedder()

    user1_chunks = [
        DocumentChunk(
            chunk_id="u1:0",
            source_id="s_ml",
            source_name="ml_notes.pdf",
            source_type="pdf",
            chunk_index=0,
            text="Reciprocal Rank Fusion combines Qdrant vector search with BM25 lexical search.",
            token_count=12,
            page_number=3,
        ),
        DocumentChunk(
            chunk_id="u1:1",
            source_id="s_ml",
            source_name="ml_notes.pdf",
            source_type="pdf",
            chunk_index=1,
            text="Photosynthesis converts sunlight into chemical energy inside chloroplasts.",
            token_count=9,
            page_number=5,
        ),
    ]
    user2_chunks = [
        DocumentChunk(
            chunk_id="u2:0",
            source_id="s_other",
            source_name="secret.pdf",
            source_type="pdf",
            chunk_index=0,
            text="Reciprocal Rank Fusion secret document belonging to user two.",
            token_count=10,
            page_number=1,
        )
    ]

    store.upsert_chunks(1, user1_chunks, embedder.embed_texts([c.text for c in user1_chunks]))
    store.upsert_chunks(2, user2_chunks, embedder.embed_texts([c.text for c in user2_chunks]))

    searcher = HybridSearcher(vector_store=store, embedder=embedder)
    results = searcher.search(user_id=1, query="Reciprocal Rank Fusion BM25", top_k=5)
    assert len(results) >= 1
    assert all(r.user_id == 1 for r in results)
    assert results[0].chunk_id == "u1:0"

    reranker = FlashRankReranker(enabled=False)
    reranked = reranker.rerank("Reciprocal Rank Fusion BM25", results, top_k=2)
    assert len(reranked) >= 1
    assert reranked[0].chunk_id == "u1:0"
    assert reranked[0].retrieval_method == "rrf_fallback"


def test_rag_workflow_citation_filtering_and_refusal() -> None:
    store = QdrantVectorStore(location=":memory:", collection_name="test_rag")
    embedder = KeywordHashEmbedder()
    chunk = DocumentChunk(
        chunk_id="u1:0",
        source_id="s_ml",
        source_name="ml_notes.pdf",
        source_type="pdf",
        chunk_index=0,
        text="Reciprocal Rank Fusion combines Qdrant vector search with BM25.",
        token_count=10,
        page_number=3,
    )
    store.upsert_chunks(1, [chunk], embedder.embed_texts([chunk.text]))
    searcher = HybridSearcher(vector_store=store, embedder=embedder)
    reranker = FlashRankReranker(enabled=False)

    # Relevant path strips hallucinated citations and preserves verified citation
    grounded_graph = RAGWorkflow(searcher, reranker, StubLLMProvider(relevant=True))
    res = grounded_graph.run(query="What does RRF combine?", user_id=1)
    assert res["refused"] is False
    assert res["citations"] == ["[ml_notes.pdf, p. 3]"]
    assert "[ml_notes.pdf, p. 3]" not in res["answer"]

    # Irrelevant path routes to refuse node with empty citations
    refusal_graph = RAGWorkflow(searcher, reranker, StubLLMProvider(relevant=False))
    refused = refusal_graph.run(query="What is the capital of Mars?", user_id=1)
    assert refused["refused"] is True
    assert refused["citations"] == []


def test_grade_recall_answer_persists_attempt_and_weak_topic(tmp_path) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'recall.db'}")
    init_db(engine)
    SessionLocal = sessionmaker(bind=engine)
    db = SessionLocal()

    user = Users(email="learner@learnsphere.ai", hashed_password="hashed-password", is_active=True)
    db.add(user)
    db.commit()
    db.refresh(user)

    doc = Documents(
        user_id=user.id,
        source_id="s_ml",
        source_name="ml_notes.pdf",
        source_type="pdf",
        chunk_count=1,
    )
    db.add(doc)
    db.commit()

    store = QdrantVectorStore(location=":memory:", collection_name="test_recall_store")
    embedder = KeywordHashEmbedder()
    chunk = DocumentChunk(
        chunk_id="u1:0",
        source_id="s_ml",
        source_name="ml_notes.pdf",
        source_type="pdf",
        chunk_index=0,
        text="Reciprocal Rank Fusion uses k=60 as the smoothing constant.",
        token_count=11,
        page_number=3,
    )
    store.upsert_chunks(user.id, [chunk], embedder.embed_texts([chunk.text]))

    result = grade_recall_answer(
        user_id=user.id,
        source_id="s_ml",
        question="What constant k does RRF typically use?",
        user_answer="It uses k=1.",
        expected_answer="k=60",
        db=db,
        vector_store=store,
        llm_provider=StubLLMProvider(),
    )
    assert result.is_correct is False
    assert result.citation_label == "[ml_notes.pdf, p. 3]"

    attempts = db.query(QuizAttempts).filter(QuizAttempts.user_id == user.id).all()
    weak = db.query(WeakTopics).filter(WeakTopics.user_id == user.id).all()
    assert len(attempts) == 1
    assert len(weak) == 1
    assert weak[0].topic == "Reciprocal Rank Fusion"
    assert weak[0].error_count == 1
    db.close()
    engine.dispose()

