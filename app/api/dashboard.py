"""Protected Dashboard Insights route returning live SQLite learning metrics."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.auth.security import get_current_user
from app.db.database import get_db
from app.db.models import ChatMessages, Documents, Flashcard, RecallAttempt, Users

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


def _ensure_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


class RecentActivityItem(BaseModel):
    """Single recent learning activity entry for the Dashboard widget."""

    kind: str
    label: str
    timestamp: datetime


class DashboardInsightsResponse(BaseModel):
    """Live SQLite study and spaced-repetition metrics for the authenticated user."""

    total_sources: int
    total_questions_asked: int
    total_cards_generated: int
    cards_due_today: int
    cards_mastered: int
    mastery_pct: float
    recall_accuracy_pct: float
    total_reviews: int
    recent_activity: list[RecentActivityItem] = Field(default_factory=list)
    study_tip: str


@router.get("/insights", response_model=DashboardInsightsResponse)
def get_dashboard_insights(
    current_user: Users = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DashboardInsightsResponse:
    """Return live study insights aggregated from Documents, ChatMessages, Flashcard, and RecallAttempt."""
    uid = current_user.id
    now = datetime.now(timezone.utc)

    docs = (
        db.query(Documents)
        .filter(Documents.user_id == uid)
        .order_by(Documents.created_at.desc())
        .all()
    )
    total_sources = len(docs)

    total_questions_asked = (
        db.query(ChatMessages)
        .filter(ChatMessages.user_id == uid, ChatMessages.role == "user")
        .count()
    )

    cards = db.query(Flashcard).filter(Flashcard.user_id == uid).all()
    total_cards_generated = len(cards)
    cards_due_today = sum(1 for c in cards if _ensure_utc(c.next_review_at) <= now)
    cards_mastered = sum(1 for c in cards if c.interval_days >= 7)
    mastery_pct = (
        round((cards_mastered / total_cards_generated) * 100.0, 1)
        if total_cards_generated > 0
        else 0.0
    )

    attempts = (
        db.query(RecallAttempt)
        .filter(RecallAttempt.user_id == uid)
        .order_by(RecallAttempt.created_at.desc(), RecallAttempt.id.desc())
        .all()
    )
    total_reviews = len(attempts)
    correct_reviews = sum(1 for a in attempts if a.is_correct)
    recall_accuracy_pct = (
        round((correct_reviews / total_reviews) * 100.0, 1)
        if total_reviews > 0
        else 0.0
    )

    recent_items: list[RecentActivityItem] = []
    for att in attempts[:4]:
        outcome = "correct" if att.is_correct else "missed"
        recent_items.append(
            RecentActivityItem(
                kind=att.mode,
                label=f"Reviewed {att.mode} ({att.confidence}, {outcome})",
                timestamp=_ensure_utc(att.created_at),
            )
        )
    for doc in docs[:3]:
        recent_items.append(
            RecentActivityItem(
                kind="ingest",
                label=f"Added {doc.source_name}",
                timestamp=_ensure_utc(doc.created_at),
            )
        )
    recent_items.sort(key=lambda item: item.timestamp, reverse=True)
    recent_activity = recent_items[:5]

    if total_sources == 0:
        study_tip = "Upload a PDF or YouTube lecture in AI Studio to unlock flashcards and Q&A."
    elif total_cards_generated == 0:
        study_tip = "Generate your first flashcard deck in Active Recall to start spaced-repetition mastery."
    elif cards_due_today > 0:
        study_tip = f"You have {cards_due_today} card{'s' if cards_due_today != 1 else ''} due today—a quick 3-minute review boosts retention."
    elif recall_accuracy_pct < 70.0 and total_reviews > 0:
        study_tip = "Focus on cards rated 'Again' or 'Hard' in Active Recall to reinforce weak concepts."
    else:
        study_tip = "All due cards are caught up! Try asking follow-up questions in AI Studio or adding another source."

    return DashboardInsightsResponse(
        total_sources=total_sources,
        total_questions_asked=total_questions_asked,
        total_cards_generated=total_cards_generated,
        cards_due_today=cards_due_today,
        cards_mastered=cards_mastered,
        mastery_pct=mastery_pct,
        recall_accuracy_pct=recall_accuracy_pct,
        total_reviews=total_reviews,
        recent_activity=recent_activity,
        study_tip=study_tip,
    )

