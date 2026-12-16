"""SQLAlchemy engine and session management (SQLite default, PostgreSQL via DATABASE_URL)."""

from __future__ import annotations

from collections.abc import Generator
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings


class Base(DeclarativeBase):
    """Base declarative class for all LearnSphere AI ORM models."""


@lru_cache(maxsize=1)
def get_engine(database_url: str | None = None) -> Engine:
    """Create and cache a SQLAlchemy engine for the configured database URL."""
    url = database_url or get_settings().database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args, pool_pre_ping=True)


def SessionLocal() -> Session:
    """Return a new SQLAlchemy session bound to the configured engine."""
    factory = sessionmaker(autocommit=False, autoflush=False, bind=get_engine())
    return factory()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a database session and closing it afterward."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db(engine: Engine | None = None) -> None:
    """Enable pgvector on PostgreSQL and create all tables defined on `Base.metadata`."""
    import app.db.models  # noqa: F401

    target_engine = engine or get_engine()
    if target_engine.dialect.name == "postgresql":
        with target_engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(bind=target_engine)

