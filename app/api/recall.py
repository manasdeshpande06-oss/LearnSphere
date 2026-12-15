"""Protected Active Recall routes for quiz generation and source-grounded grading."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.auth.security import get_current_user
from app.config import LLMProvider
from app.db.database import get_db
from app.db.models import Users
from app.dependencies import get_llm, get_vector_store
from app.retrieval.vector_store import QdrantVectorStore
from app.workflows.recall_generator import (
    RecallGradeResult,
    RecallQuestionItem,
    generate_recall_questions,
    grade_recall_answer,
)

router = APIRouter(prefix="/recall", tags=["recall"])


class RecallGenerateRequest(BaseModel):
    """Request payload for generating active recall questions."""

    source_id: str = Field(..., min_length=1)
    num_questions: int = Field(default=5, ge=1, le=20)


class RecallGenerateResponse(BaseModel):
    """Structured active recall quiz generated from a source."""

    source_id: str
    questions: list[RecallQuestionItem]


class RecallGradeRequest(BaseModel):
    """Request payload for grading a user's active recall response."""

    source_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    user_answer: str = Field(..., min_length=1)
    expected_answer: str = Field(..., min_length=1)
    question_type: Literal["mcq", "short_answer"] = "short_answer"


@router.post("/generate", response_model=RecallGenerateResponse)
def generate_recall(
    payload: RecallGenerateRequest,
    current_user: Users = Depends(get_current_user),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    llm_provider: LLMProvider = Depends(get_llm),
) -> RecallGenerateResponse:
    """Generate structured MCQ and short-answer recall questions for an ingested source."""
    try:
        questions = generate_recall_questions(
            user_id=current_user.id,
            source_id=payload.source_id,
            num_questions=payload.num_questions,
            vector_store=vector_store,
            llm_provider=llm_provider,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return RecallGenerateResponse(source_id=payload.source_id, questions=questions)


@router.post("/grade", response_model=RecallGradeResult)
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

