"""Protected Active Recall routes for quiz generation, SM-2 flashcards, and grading."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.auth.rate_limit import rate_limit_by_user
from app.auth.security import get_current_user
from app.config import LLMProvider
from app.db.database import get_db
from app.db.models import Flashcard, RecallAttempt, Users
from app.dependencies import get_llm, get_vector_store
from app.retrieval.vector_store import QdrantVectorStore
from app.workflows.recall_generator import (
    ConfidenceLevel,
    RecallGradeResult,
    RecallQuestionItem,
    apply_sm2_review,
    generate_flashcards_for_user,
    generate_recall_questions,
    grade_recall_answer,
)

router = APIRouter(prefix="/recall", tags=["recall"])


def _ensure_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


class FlashcardOut(BaseModel):
    """Serialized spaced-repetition flashcard."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    source_id: str | None = None
    question: str
    answer: str
    citation: str
    ease_factor: float
    interval_days: int
    repetitions: int
    next_review_at: datetime
    created_at: datetime


class RecallGenerateRequest(BaseModel):
    """Request payload supporting both quiz questions (num_questions) and flashcards (count)."""

    source_id: str | None = None
    num_questions: int | None = Field(default=None, ge=1, le=20)
    count: int | None = Field(default=None, ge=1, le=20)
    mode: Literal["auto", "quiz", "flashcards"] = "auto"


class RecallGenerateResponse(BaseModel):
    """Structured active recall quiz or flashcard deck response."""

    source_id: str
    questions: list[RecallQuestionItem] = Field(default_factory=list)
    cards: list[FlashcardOut] = Field(default_factory=list)


class RecallDueResponse(BaseModel):
    """Flashcards due for spaced-repetition review."""

    cards: list[FlashcardOut]
    total_cards: int
    due_count: int


class RecallReviewRequest(BaseModel):
    """SM-2 confidence rating payload for a single flashcard."""

    card_id: int
    confidence: ConfidenceLevel


class RecallGradeRequest(BaseModel):
    """Request payload for grading a user's active recall response."""

    source_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1, max_length=4000)
    user_answer: str = Field(..., min_length=1, max_length=4000)
    expected_answer: str = Field(..., min_length=1, max_length=4000)
    question_type: Literal["mcq", "short_answer"] = "short_answer"


@router.post(
    "/generate",
    response_model=RecallGenerateResponse,
    dependencies=[Depends(rate_limit_by_user("recall_study", lambda s: s.rate_limit_recall_per_hour, 3600.0))],
)
def generate_recall(
    payload: RecallGenerateRequest,
    current_user: Users = Depends(get_current_user),
    db: Session = Depends(get_db),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    llm_provider: LLMProvider = Depends(get_llm),
) -> RecallGenerateResponse:
    """Generate grounded quiz questions (legacy quiz mode) or SM-2 flashcards."""
    is_quiz_mode = payload.mode == "quiz" or (
        payload.mode == "auto" and payload.num_questions is not None and payload.count is None
    )

    if is_quiz_mode:
        if not payload.source_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="source_id is required when generating quiz questions.",
            )
        try:
            questions = generate_recall_questions(
                user_id=current_user.id,
                source_id=payload.source_id,
                num_questions=payload.num_questions or 5,
                vector_store=vector_store,
                llm_provider=llm_provider,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return RecallGenerateResponse(source_id=payload.source_id, questions=questions, cards=[])

    target_count = payload.count or payload.num_questions or 5
    try:
        cards = generate_flashcards_for_user(
            user_id=current_user.id,
            source_id=payload.source_id,
            count=target_count,
            db=db,
            vector_store=vector_store,
            llm_provider=llm_provider,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return RecallGenerateResponse(
        source_id=payload.source_id or "all",
        questions=[],
        cards=[FlashcardOut.model_validate(card) for card in cards],
    )


@router.get("/due", response_model=RecallDueResponse)
def get_due_flashcards(
    source_id: str | None = Query(default=None),
    include_all: bool = Query(default=False),
    current_user: Users = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> RecallDueResponse:
    """Return flashcards due for spaced-repetition review (or all cards when include_all=true)."""
    query = db.query(Flashcard).filter(Flashcard.user_id == current_user.id)
    if source_id:
        query = query.filter(Flashcard.source_id == source_id)
    all_cards = query.order_by(Flashcard.next_review_at.asc(), Flashcard.id.asc()).all()

    now = datetime.now(timezone.utc)
    due_cards = [c for c in all_cards if _ensure_utc(c.next_review_at) <= now]
    selected = all_cards if include_all else due_cards

    return RecallDueResponse(
        cards=[FlashcardOut.model_validate(c) for c in selected],
        total_cards=len(all_cards),
        due_count=len(due_cards),
    )


@router.post("/review", response_model=FlashcardOut)
def review_flashcard(
    payload: RecallReviewRequest,
    current_user: Users = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> FlashcardOut:
    """Apply SM-2 review interval update and record a RecallAttempt."""
    card = (
        db.query(Flashcard)
        .filter(Flashcard.id == payload.card_id, Flashcard.user_id == current_user.id)
        .first()
    )
    if card is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Flashcard not found.",
        )

    apply_sm2_review(card, payload.confidence)
    db.add(
        RecallAttempt(
            user_id=current_user.id,
            source_id=card.source_id,
            mode="flashcard",
            is_correct=payload.confidence != "again",
            confidence=payload.confidence,
        )
    )
    db.commit()
    db.refresh(card)
    return FlashcardOut.model_validate(card)


@router.post(
    "/grade",
    response_model=RecallGradeResult,
    dependencies=[Depends(rate_limit_by_user("recall_study", lambda s: s.rate_limit_recall_per_hour, 3600.0))],
)
def grade_recall(
    payload: RecallGradeRequest,
    current_user: Users = Depends(get_current_user),
    db: Session = Depends(get_db),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    llm_provider: LLMProvider = Depends(get_llm),
) -> RecallGradeResult:
    """Grade a learner's answer against source chunks and persist attempt + weak topics."""
    try:
        return grade_recall_answer(
            user_id=current_user.id,
            source_id=payload.source_id,
            question=payload.question,
            user_answer=payload.user_answer,
            expected_answer=payload.expected_answer,
            db=db,
            vector_store=vector_store,
            llm_provider=llm_provider,
            question_type=payload.question_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
