"""SQLAlchemy ORM models for users, ingested documents, study sessions, and recall tracking."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from pgvector.sqlalchemy import Vector as PgVectorType
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, TypeDecorator, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


class JsonVector(TypeDecorator):
    """JSON-serialized float vector fallback for SQLite dev and unit test engines."""

    impl = Text
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: Any) -> str | None:
        if value is None:
            return None
        return json.dumps([float(v) for v in value])

    def process_result_value(self, value: Any, dialect: Any) -> list[float] | None:
        if value is None:
            return None
        if isinstance(value, str):
            return [float(v) for v in json.loads(value)]
        return [float(v) for v in value]


EmbeddingColumnType = PgVectorType().with_variant(JsonVector(), "sqlite")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Users(Base):
    """Registered user account authenticated via native JWT."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, nullable=False, index=True)
    hashed_password: Mapped[str] = mapped_column(String(512), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    documents: Mapped[list[Documents]] = relationship(back_populates="user", cascade="all, delete-orphan")
    study_sessions: Mapped[list[StudySessions]] = relationship(back_populates="user", cascade="all, delete-orphan")
    quiz_attempts: Mapped[list[QuizAttempts]] = relationship(back_populates="user", cascade="all, delete-orphan")
    weak_topics: Mapped[list[WeakTopics]] = relationship(back_populates="user", cascade="all, delete-orphan")
    study_plans: Mapped[list[StudyPlans]] = relationship(back_populates="user", cascade="all, delete-orphan")
    chat_messages: Mapped[list[ChatMessages]] = relationship(back_populates="user", cascade="all, delete-orphan")
    flashcards: Mapped[list[Flashcard]] = relationship(back_populates="user", cascade="all, delete-orphan")
    recall_attempts: Mapped[list[RecallAttempt]] = relationship(back_populates="user", cascade="all, delete-orphan")
    document_chunks: Mapped[list[DocumentChunks]] = relationship(back_populates="user", cascade="all, delete-orphan")


class Documents(Base):
    """Metadata for an ingested PDF document or YouTube lecture transcript."""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    source_id: Mapped[str] = mapped_column(String(128), unique=True, nullable=False, index=True)
    source_name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)  # "pdf" or "youtube"
    source_uri: Mapped[str | None] = mapped_column(String(512), nullable=True)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user: Mapped[Users] = relationship(back_populates="documents")
    study_sessions: Mapped[list[StudySessions]] = relationship(back_populates="document")
    quiz_attempts: Mapped[list[QuizAttempts]] = relationship(back_populates="document")
    weak_topics: Mapped[list[WeakTopics]] = relationship(back_populates="document")


class StudySessions(Base):
    """Tracked active recall / Q&A study session linked to a user and optional document."""

    __tablename__ = "study_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    document_id: Mapped[int | None] = mapped_column(
        ForeignKey("documents.id", ondelete="SET NULL"), nullable=True, index=True
    )
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_seconds: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    questions_answered: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    correct_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    user: Mapped[Users] = relationship(back_populates="study_sessions")
    document: Mapped[Documents | None] = relationship(back_populates="study_sessions")


class QuizAttempts(Base):
    """Individual active recall question attempt and LLM/source-grounded grading result."""

    __tablename__ = "quiz_attempts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    document_id: Mapped[int | None] = mapped_column(
        ForeignKey("documents.id", ondelete="SET NULL"), nullable=True, index=True
    )
    topic: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    question_type: Mapped[str] = mapped_column(String(32), nullable=False)  # "mcq" or "short_answer"
    question: Mapped[str] = mapped_column(Text, nullable=False)
    user_answer: Mapped[str] = mapped_column(Text, nullable=False)
    expected_answer: Mapped[str] = mapped_column(Text, nullable=False)
    is_correct: Mapped[bool] = mapped_column(Boolean, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    feedback: Mapped[str] = mapped_column(Text, nullable=False)
    citation_label: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user: Mapped[Users] = relationship(back_populates="quiz_attempts")
    document: Mapped[Documents | None] = relationship(back_populates="quiz_attempts")


class WeakTopics(Base):
    """Aggregated topic weaknesses derived from graded active recall attempts."""

    __tablename__ = "weak_topics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    document_id: Mapped[int | None] = mapped_column(
        ForeignKey("documents.id", ondelete="SET NULL"), nullable=True, index=True
    )
    topic: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    error_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    mastery_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    last_missed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user: Mapped[Users] = relationship(back_populates="weak_topics")
    document: Mapped[Documents | None] = relationship(back_populates="weak_topics")


class StudyPlans(Base):
    """User-created personalized study plan with outline, notes, diagram, flashcards, and quiz."""

    __tablename__ = "study_plans"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    subject: Mapped[str] = mapped_column(String(255), nullable=False)
    goal: Mapped[str] = mapped_column(Text, nullable=False)
    academic_level: Mapped[str] = mapped_column(String(128), nullable=False)
    difficulty: Mapped[str] = mapped_column(String(64), nullable=False)
    language: Mapped[str] = mapped_column(String(64), nullable=False)
    learning_style: Mapped[str] = mapped_column(String(128), nullable=False)
    keywords_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    output_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user: Mapped[Users] = relationship(back_populates="study_plans")


class ChatMessages(Base):
    """Recent Q&A conversation turns used for conversational follow-up query rewriting."""

    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    source_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    role: Mapped[str] = mapped_column(String(32), nullable=False)  # "user" or "assistant"
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user: Mapped[Users] = relationship(back_populates="chat_messages")


class Flashcard(Base):
    """Spaced-repetition flashcard generated from an ingested source."""

    __tablename__ = "flashcards"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    source_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    citation: Mapped[str] = mapped_column(String(255), nullable=False)
    ease_factor: Mapped[float] = mapped_column(Float, default=2.5, nullable=False)
    interval_days: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    repetitions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    next_review_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user: Mapped[Users] = relationship(back_populates="flashcards")


class RecallAttempt(Base):
    """Individual active recall review outcome across flashcard or quiz mode."""

    __tablename__ = "recall_attempts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    source_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)  # "flashcard" or "quiz"
    is_correct: Mapped[bool] = mapped_column(Boolean, nullable=False)
    confidence: Mapped[str] = mapped_column(String(32), nullable=False)  # "again", "hard", "good", "easy"
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user: Mapped[Users] = relationship(back_populates="recall_attempts")


class DocumentChunks(Base):
    """Indexed document chunk text, provenance metadata, and pgvector embedding."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("user_id", "chunk_id", name="uq_document_chunks_user_chunk"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    source_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    source_name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    chunk_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_text: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    start_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    citation_label: Mapped[str] = mapped_column(String(255), nullable=False)
    ingestion_method: Mapped[str | None] = mapped_column(String(64), nullable=True)
    metadata_json: Mapped[str] = mapped_column("metadata", Text, default="{}", nullable=False)
    embedding_dim: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    embedding: Mapped[list[float]] = mapped_column(EmbeddingColumnType, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user: Mapped[Users] = relationship(back_populates="document_chunks")

