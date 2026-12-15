"""Structured Active Recall question generator, source-grounded grader, and SQL persistence."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from sqlalchemy.orm import Session

from app.config import LLMProvider
from app.db.models import Documents, Flashcard, QuizAttempts, RecallAttempt, StudySessions, WeakTopics
from app.retrieval.hybrid_search import tokenize_for_bm25
from app.retrieval.vector_store import QdrantVectorStore, RetrievedChunk
from app.workflows.rag_graph import coerce_retrieved_chunks, strip_inline_citations


class RecallQuestionItem(BaseModel):
    """A single generated active recall question grounded in a source chunk."""

    question_type: Literal["mcq", "short_answer"]
    topic: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    options: list[str] = Field(default_factory=list)
    correct_option: str | None = None
    expected_answer: str = Field(..., min_length=1)
    explanation: str = Field(..., min_length=1)
    citation_label: str = Field(..., min_length=1)


class RecallQuestionSet(BaseModel):
    """Batch of active recall questions generated for a source document."""

    questions: list[RecallQuestionItem] = Field(default_factory=list)


class RecallGradeResult(BaseModel):
    """Structured grading output returned and persisted for a user answer."""

    is_correct: bool
    score: float = Field(..., ge=0.0, le=1.0)
    feedback: str = Field(..., min_length=1)
    topic: str = Field(..., min_length=1)
    citation_label: str = Field(..., min_length=1)


def _select_representative_chunks(
    chunks: list[RetrievedChunk],
    max_chunks: int = 12,
) -> list[RetrievedChunk]:
    if len(chunks) <= max_chunks:
        return chunks
    step = len(chunks) / max_chunks
    return [chunks[int(i * step)] for i in range(max_chunks)]


def generate_recall_questions(
    user_id: int,
    source_id: str,
    num_questions: int,
    vector_store: QdrantVectorStore,
    llm_provider: LLMProvider,
) -> list[RecallQuestionItem]:
    """Generate structured MCQ and short-answer questions grounded in an ingested source."""
    chunks = vector_store.get_chunks(user_id=user_id, source_id=source_id)
    if not chunks:
        raise ValueError(f"No indexed chunks found for source_id={source_id!r}.")

    selected = _select_representative_chunks(chunks, max_chunks=12)
    valid_labels = {c.citation_label for c in selected}
    default_label = selected[0].citation_label

    context = "\n\n".join(
        f"Citation: {chunk.citation_label}\nExcerpt: {chunk.text}"
        for chunk in selected
    )
    prompt = (
        f"Generate exactly {num_questions} active recall study questions from the source excerpts below. "
        "Include a mix of multiple-choice ('mcq' with 4 options and `correct_option` matching one option) "
        "and concise 'short_answer' questions (empty `options` list). "
        "Every question MUST specify a concise `topic` and an exact `citation_label` from the excerpts.\n\n"
        f"Source Excerpts:\n{context}"
    )
    generated = llm_provider.generate_structured(
        prompt=prompt,
        response_schema=RecallQuestionSet,
        system_prompt=(
            "You are an educational assessment designer. Only test facts explicitly supported by "
            "the provided excerpts, and always copy citation_label verbatim."
        ),
    )

    items: list[RecallQuestionItem] = []
    for item in generated.questions[:num_questions]:
        label = item.citation_label if item.citation_label in valid_labels else default_label
        items.append(item.model_copy(update={"citation_label": label}))
    return items


def _find_supporting_chunks(
    question: str,
    expected_answer: str,
    chunks: list[RetrievedChunk],
    top_k: int = 4,
) -> list[RetrievedChunk]:
    if len(chunks) <= top_k:
        return chunks
    query_tokens = tokenize_for_bm25(f"{question} {expected_answer}")
    if not query_tokens:
        return chunks[:top_k]
    bm25 = BM25Okapi([tokenize_for_bm25(c.text) for c in chunks])
    scores = bm25.get_scores(query_tokens)
    ranked = sorted(zip(scores, chunks, strict=True), key=lambda pair: pair[0], reverse=True)
    return [chunk for _, chunk in ranked[:top_k]]


def grade_recall_answer(
    user_id: int,
    source_id: str,
    question: str,
    user_answer: str,
    expected_answer: str,
    db: Session,
    vector_store: QdrantVectorStore,
    llm_provider: LLMProvider,
    question_type: Literal["mcq", "short_answer"] = "short_answer",
) -> RecallGradeResult:
    """Grade a learner's answer against source chunks and persist attempt + weak topics to SQL."""
    chunks = vector_store.get_chunks(user_id=user_id, source_id=source_id)
    if not chunks:
        raise ValueError(f"No indexed chunks found for source_id={source_id!r}.")

    supporting = _find_supporting_chunks(question, expected_answer, chunks)
    valid_labels = {c.citation_label for c in supporting}
    default_label = supporting[0].citation_label
    context = "\n\n".join(
        f"Citation: {chunk.citation_label}\nExcerpt: {chunk.text}"
        for chunk in supporting
    )

    prompt = (
        f"Question: {question}\n"
        f"Expected Answer: {expected_answer}\n"
        f"Student Answer: {user_answer}\n\n"
        "Supporting Source Excerpts:\n"
        f"{context}\n\n"
        "Evaluate the student's answer strictly against the expected answer and source excerpts. "
        "Return `is_correct` (bool), `score` (0.0 to 1.0), constructive `feedback`, a short `topic` label, "
        "and the exact `citation_label` from the excerpts."
    )
    graded = llm_provider.generate_structured(
        prompt=prompt,
        response_schema=RecallGradeResult,
        system_prompt=(
            "You are a fair, accurate academic grader. Grade based strictly on conceptual correctness "
            "supported by the provided source excerpts."
        ),
    )

    verified_label = (
        graded.citation_label if graded.citation_label in valid_labels else default_label
    )
    result = graded.model_copy(update={"citation_label": verified_label})

    document = (
        db.query(Documents)
        .filter(Documents.user_id == user_id, Documents.source_id == source_id)
        .first()
    )
    document_id = document.id if document is not None else None

    attempt = QuizAttempts(
        user_id=user_id,
        document_id=document_id,
        topic=result.topic,
        question_type=question_type,
        question=question,
        user_answer=user_answer,
        expected_answer=expected_answer,
        is_correct=result.is_correct,
        score=float(result.score),
        feedback=result.feedback,
        citation_label=result.citation_label,
    )
    db.add(attempt)
    db.add(
        RecallAttempt(
            user_id=user_id,
            source_id=source_id,
            mode="quiz",
            is_correct=result.is_correct,
            confidence="good" if result.is_correct else "again",
        )
    )

    weak_topic = (
        db.query(WeakTopics)
        .filter(
            WeakTopics.user_id == user_id,
            WeakTopics.document_id == document_id,
            WeakTopics.topic == result.topic,
        )
        .first()
    )
    now = datetime.now(timezone.utc)
    if not result.is_correct or result.score < 0.7:
        if weak_topic is None:
            db.add(
                WeakTopics(
                    user_id=user_id,
                    document_id=document_id,
                    topic=result.topic,
                    error_count=1,
                    mastery_score=float(result.score),
                    last_missed_at=now,
                )
            )
        else:
            weak_topic.error_count += 1
            weak_topic.mastery_score = round((weak_topic.mastery_score + float(result.score)) / 2, 3)
            weak_topic.last_missed_at = now
    elif weak_topic is not None:
        weak_topic.mastery_score = round(
            min(1.0, (weak_topic.mastery_score + float(result.score)) / 2), 3
        )

    session_row = (
        db.query(StudySessions)
        .filter(
            StudySessions.user_id == user_id,
            StudySessions.document_id == document_id,
        )
        .order_by(StudySessions.id.desc())
        .first()
    )
    if session_row is None:
        db.add(
            StudySessions(
                user_id=user_id,
                document_id=document_id,
                questions_answered=1,
                correct_count=1 if result.is_correct else 0,
            )
        )
    else:
        session_row.questions_answered += 1
        if result.is_correct:
            session_row.correct_count += 1
        session_row.ended_at = now

    db.commit()
    return result


ConfidenceLevel = Literal["again", "hard", "good", "easy"]


class FlashcardDraft(BaseModel):
    """Single flashcard generated by structured LLM output."""

    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    citation: str = Field(..., min_length=1)


class FlashcardDeckDraft(BaseModel):
    """Structured flashcard deck output."""

    cards: list[FlashcardDraft] = Field(default_factory=list)


def generate_flashcards_for_user(
    user_id: int,
    source_id: str | None,
    count: int,
    db: Session,
    vector_store: QdrantVectorStore,
    llm_provider: LLMProvider,
) -> list[Flashcard]:
    """Generate grounded flashcards from representative source chunks and save them in SQLite."""
    raw_samples = vector_store.get_representative_chunks(
        user_id=user_id,
        source_id=source_id,
        limit=12,
    )
    selected = coerce_retrieved_chunks(raw_samples)
    if not selected:
        raise ValueError("No indexed content found. Upload a PDF or YouTube source first.")

    valid_labels = [c.citation_label for c in selected]
    valid_label_set = set(valid_labels)
    default_label = valid_labels[0]

    excerpts_block = "\n\n".join(
        f"Citation: {chunk.citation_label}\nExcerpt: {chunk.text}"
        for chunk in selected
    )
    prompt = (
        f"Generate exactly {count} high-value Active Recall flashcards from the source excerpts below.\n"
        "Each flashcard must include:\n"
        "- `question`: a crisp conceptual or factual prompt (do NOT include filenames or `[..., p. X]` brackets in `question`)\n"
        "- `answer`: a concise, accurate answer grounded strictly in the excerpts (no inline filenames or `[..., p. X]` brackets in `answer`)\n"
        "- `citation`: the exact verbatim citation label from the excerpts supporting the card.\n\n"
        f"Excerpts:\n{excerpts_block}"
    )
    generated = llm_provider.generate_structured(
        prompt=prompt,
        response_schema=FlashcardDeckDraft,
        system_prompt=(
            "You create spaced-repetition flashcards grounded strictly in study materials. "
            "Never include inline filenames in question or answer text; put exact labels only in `citation`."
        ),
    )

    now = datetime.now(timezone.utc)
    created_cards: list[Flashcard] = []
    for item in generated.cards[:count]:
        citation = item.citation if item.citation in valid_label_set else default_label
        clean_q = strip_inline_citations(item.question, valid_labels) or item.question.strip()
        clean_a = strip_inline_citations(item.answer, valid_labels) or item.answer.strip()
        card = Flashcard(
            user_id=user_id,
            source_id=source_id,
            question=clean_q,
            answer=clean_a,
            citation=citation,
            ease_factor=2.5,
            interval_days=0,
            repetitions=0,
            next_review_at=now,
        )
        db.add(card)
        created_cards.append(card)

    db.commit()
    for card in created_cards:
        db.refresh(card)
    return created_cards


def apply_sm2_review(card: Flashcard, confidence: ConfidenceLevel, now: datetime | None = None) -> Flashcard:
    """Update SM-2 spaced-repetition schedule for a flashcard based on recall confidence."""
    current_time = now or datetime.now(timezone.utc)
    quality_map = {"again": 1, "hard": 3, "good": 4, "easy": 5}
    q = quality_map[confidence]

    if confidence == "again":
        card.repetitions = 0
        card.interval_days = 1
        card.ease_factor = max(1.3, round(card.ease_factor - 0.2, 2))
    else:
        if card.repetitions == 0:
            base_interval = 1
        elif card.repetitions == 1:
            base_interval = 6
        else:
            base_interval = max(1, round(card.interval_days * card.ease_factor))

        if confidence == "hard":
            card.interval_days = max(1, round(base_interval * 0.8))
        elif confidence == "easy":
            card.interval_days = max(4, round(base_interval * 1.3))
        else:
            card.interval_days = base_interval

        card.repetitions += 1
        delta_ef = 0.1 - (5 - q) * (0.08 + (5 - q) * 0.02)
        card.ease_factor = max(1.3, round(card.ease_factor + delta_ef, 2))

    card.next_review_at = current_time + timedelta(days=card.interval_days)
    return card

