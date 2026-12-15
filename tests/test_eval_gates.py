"""Automated CI/CD evaluation regression gates (offline mock mode + optional live DeepEval)."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from app.config import get_settings
from evals.run_evals import run_evaluation


def test_mock_rag_evaluation_quality_gates() -> None:
    """Enforce strict offline RAG regression thresholds without requiring external API keys."""
    report = run_evaluation(mock=True, compare=False, mode="production")
    metrics = report["results"]["production"]

    assert metrics["recall_at_5"] >= 0.85, f"Recall@5 below gate: {metrics['recall_at_5']:.2%}"
    assert metrics["faithfulness"] >= 0.85, f"Faithfulness below gate: {metrics['faithfulness']:.2%}"
    assert (
        metrics["citation_accuracy"] >= 0.85
    ), f"Citation Accuracy below gate: {metrics['citation_accuracy']:.2%}"
    assert (
        metrics["refusal_accuracy"] >= 0.65
    ), f"Refusal Accuracy below gate: {metrics['refusal_accuracy']:.2%}"


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_EVALS") != "1" or not os.getenv("GEMINI_API_KEY"),
    reason="Live DeepEval gates require RUN_LIVE_EVALS=1 and GEMINI_API_KEY.",
)
def test_live_deepeval_rag_gates() -> None:
    """Run DeepEval Faithfulness and AnswerRelevancy gates using Gemini as LLM judge."""
    from deepeval import assert_test
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.models import GeminiModel
    from deepeval.test_case import LLMTestCase

    settings = get_settings()
    judge = GeminiModel(
        model=settings.llm_model,
        api_key=settings.gemini_api_key,
    )
    faithfulness_metric = FaithfulnessMetric(threshold=0.80, model=judge, async_mode=False)
    relevancy_metric = AnswerRelevancyMetric(threshold=0.80, model=judge, async_mode=False)

    report = run_evaluation(mock=False, compare=False, mode="production")
    cases = report["results"]["production"]["cases"]

    answerable_cases = [c for c in cases if not c["should_refuse"]]
    refusal_cases = [c for c in cases if c["should_refuse"]]

    assert all(c["refused"] for c in refusal_cases), "Out-of-scope query was not refused."

    for case in answerable_cases:
        test_case = LLMTestCase(
            input=case["query"],
            actual_output=case["answer"],
            retrieval_context=case["retrieval_context"],
        )
        assert_test(test_case, [faithfulness_metric, relevancy_metric])

