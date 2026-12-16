"""Protected study plan creation, listing, and deletion routes."""

from __future__ import annotations

import json
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy.orm import Session

from app.auth.rate_limit import rate_limit_by_user
from app.auth.security import get_current_user
from app.config import LLMProvider
from app.db.database import get_db
from app.db.models import StudyPlans, Users
from app.dependencies import get_llm

router = APIRouter(prefix="/study", tags=["study"])


class StudyPlanCreateRequest(BaseModel):
    """Payload submitted by CreateStudyPlanModal."""

    title: str = Field(..., min_length=1, max_length=255)
    subject: str = Field(..., min_length=1, max_length=255)
    goal: str = Field(..., min_length=1, max_length=1000)
    academicLevel: str = Field(..., min_length=1, max_length=128)
    difficulty: str = Field(..., min_length=1, max_length=64)
    language: str = Field(..., min_length=1, max_length=64)
    learningStyle: str = Field(..., min_length=1, max_length=128)
    keywords: list[Annotated[str, StringConstraints(max_length=64)]] = Field(
        default_factory=list, max_length=10
    )


class FlashcardItem(BaseModel):
    question: str
    answer: str


class StudyQuizItem(BaseModel):
    question: str
    options: list[str] = Field(default_factory=list)
    answer: str
    explanation: str = ""


class StudyPlanOutput(BaseModel):
    courseOutline: list[str] = Field(default_factory=list)
    notes: str = ""
    diagram: str = ""
    flashcards: list[FlashcardItem] = Field(default_factory=list)
    quiz: list[StudyQuizItem] = Field(default_factory=list)


def _serialize_plan(plan: StudyPlans) -> dict[str, Any]:
    return {
        "_id": str(plan.id),
        "id": str(plan.id),
        "title": plan.title,
        "subject": plan.subject,
        "goal": plan.goal,
        "academicLevel": plan.academic_level,
        "difficulty": plan.difficulty,
        "language": plan.language,
        "learningStyle": plan.learning_style,
        "keywords": json.loads(plan.keywords_json or "[]"),
        "output": json.loads(plan.output_json or "{}"),
        "totalChapters": len(json.loads(plan.output_json or "{}").get("courseOutline", [])),
        "progress": 0,
        "createdAt": plan.created_at.isoformat(),
    }


@router.post(
    "/create",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_by_user("recall_study", lambda s: s.rate_limit_recall_per_hour, 3600.0))],
)
def create_study_plan(
    payload: StudyPlanCreateRequest,
    current_user: Users = Depends(get_current_user),
    db: Session = Depends(get_db),
    llm_provider: LLMProvider = Depends(get_llm),
) -> dict[str, Any]:
    """Generate a personalized study schedule, notes, diagram, flashcards, and quiz."""
    keywords_clean = [kw.strip() for kw in payload.keywords if kw.strip()]
    prompt = (
        f"Create a structured, personalized study plan for a learner.\n"
        f"Title: {payload.title}\n"
        f"Subject: {payload.subject}\n"
        f"Goal: {payload.goal}\n"
        f"Academic Level: {payload.academicLevel}\n"
        f"Difficulty: {payload.difficulty}\n"
        f"Language: {payload.language}\n"
        f"Learning Style: {payload.learningStyle}\n"
        f"Keywords: {', '.join(keywords_clean) if keywords_clean else payload.subject}\n\n"
        "Return:\n"
        "- `courseOutline`: 5 concise ordered schedule/chapter titles.\n"
        "- `notes`: clear Markdown study notes organized by those chapters with key takeaways and a study schedule.\n"
        "- `diagram`: a valid Mermaid `flowchart TD` diagram (always quote labels with parentheses/brackets, e.g. A[\"Topic\"]).\n"
        "- `flashcards`: 4 concise question/answer flashcards.\n"
        "- `quiz`: 4 multiple-choice questions (`options` of 4 strings, `answer` matching one option verbatim, and `explanation`)."
    )
    generated = llm_provider.generate_structured(
        prompt=prompt,
        response_schema=StudyPlanOutput,
        system_prompt=(
            "You are an expert curriculum designer. Produce clear, accurate educational material "
            "and valid Mermaid flowchart syntax."
        ),
    )

    plan = StudyPlans(
        user_id=current_user.id,
        title=payload.title.strip(),
        subject=payload.subject.strip(),
        goal=payload.goal.strip(),
        academic_level=payload.academicLevel.strip(),
        difficulty=payload.difficulty.strip(),
        language=payload.language.strip(),
        learning_style=payload.learningStyle.strip(),
        keywords_json=json.dumps(keywords_clean),
        output_json=generated.model_dump_json(),
    )
    db.add(plan)
    db.commit()
    db.refresh(plan)
    return _serialize_plan(plan)


@router.get("/my-materials")
def get_my_materials(
    current_user: Users = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """Return all study plans created by the authenticated user."""
    plans = (
        db.query(StudyPlans)
        .filter(StudyPlans.user_id == current_user.id)
        .order_by(StudyPlans.created_at.desc())
        .all()
    )
    return [_serialize_plan(p) for p in plans]


@router.delete("/{plan_id}", status_code=status.HTTP_200_OK)
def delete_study_plan(
    plan_id: int,
    current_user: Users = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, bool]:
    """Delete a study plan owned by the authenticated user."""
    plan = (
        db.query(StudyPlans)
        .filter(StudyPlans.id == plan_id, StudyPlans.user_id == current_user.id)
        .first()
    )
    if plan is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Study plan not found.",
        )
    db.delete(plan)
    db.commit()
    return {"ok": True}

