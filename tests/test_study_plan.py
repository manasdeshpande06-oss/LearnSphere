"""Pytest suite for /api/study/create, /api/study/my-materials, and /api/study/{plan_id}."""

from __future__ import annotations

from typing import TypeVar

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api.study import FlashcardItem, StudyPlanOutput, StudyQuizItem
from app.db.database import get_db, init_db
from app.dependencies import get_llm
from app.main import create_app

T = TypeVar("T", bound=BaseModel)


class StudyStubLLM:
    def generate_text(self, prompt: str, system_prompt: str | None = None) -> str:
        return "Stub"

    def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
        system_prompt: str | None = None,
    ) -> T:
        if response_schema is StudyPlanOutput:
            return StudyPlanOutput(
                courseOutline=["Week 1: Linear Algebra", "Week 2: Gradient Descent"],
                notes="# Study Plan\n\nFocus on matrix calculus and optimization.",
                diagram='flowchart TD\n  A["Linear Algebra"] --> B["Gradient Descent"]',
                flashcards=[FlashcardItem(question="What is a gradient?", answer="Vector of partial derivatives.")],
                quiz=[
                    StudyQuizItem(
                        question="What does SGD stand for?",
                        options=["Stochastic Gradient Descent", "Simple Graph Data", "Static Grid Delta", "None"],
                        answer="Stochastic Gradient Descent",
                        explanation="SGD updates weights using mini-batch gradient estimates.",
                    )
                ],
            )  # type: ignore[return-value]
        raise ValueError(f"Unsupported schema {response_schema}")


@pytest.fixture()
def study_client(tmp_path):
    db_path = tmp_path / "study.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    init_db(engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    app = create_app()

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_llm] = lambda: StudyStubLLM()

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()
    engine.dispose()


def _auth_headers(client: TestClient, email: str) -> dict[str, str]:
    res = client.post("/api/auth/register", json={"email": email, "password": "password-123"})
    assert res.status_code == 201
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_create_list_and_delete_study_plan_with_user_isolation(study_client: TestClient) -> None:
    assert study_client.get("/api/study/my-materials").status_code == 401

    headers_a = _auth_headers(study_client, "planner_a@learnsphere.ai")
    headers_b = _auth_headers(study_client, "planner_b@learnsphere.ai")

    create_res = study_client.post(
        "/api/study/create",
        headers=headers_a,
        json={
            "title": "ML Exam Prep",
            "subject": "Machine Learning",
            "goal": "Master optimization in 2 weeks",
            "academicLevel": "University",
            "difficulty": "Intermediate",
            "language": "English",
            "learningStyle": "Visual",
            "keywords": ["adamw", "sgd"],
        },
    )
    assert create_res.status_code == 201, create_res.text
    created = create_res.json()
    assert created["title"] == "ML Exam Prep"
    assert created["totalChapters"] == 2
    assert len(created["output"]["flashcards"]) == 1
    assert len(created["output"]["quiz"]) == 1

    # User A sees it; User B does not
    list_a = study_client.get("/api/study/my-materials", headers=headers_a)
    assert list_a.status_code == 200 and len(list_a.json()) == 1
    list_b = study_client.get("/api/study/my-materials", headers=headers_b)
    assert list_b.status_code == 200 and list_b.json() == []

    # User B cannot delete User A's plan
    del_b = study_client.delete(f"/api/study/{created['id']}", headers=headers_b)
    assert del_b.status_code == 404

    # User A can delete their own plan
    del_a = study_client.delete(f"/api/study/{created['id']}", headers=headers_a)
    assert del_a.status_code == 200
    assert study_client.get("/api/study/my-materials", headers=headers_a).json() == []

