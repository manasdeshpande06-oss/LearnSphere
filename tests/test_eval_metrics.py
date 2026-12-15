"""Unit tests for retrieval ranking metrics (MRR@k)."""

from __future__ import annotations

import math

from evals.run_evals import compute_mrr_at_k


def test_compute_mrr_at_k_ranks_and_edge_cases() -> None:
    expected = {"[ml_systems_notes.pdf, p. 3]"}

    # Relevant item at rank 1 -> 1.0
    assert compute_mrr_at_k(["[ml_systems_notes.pdf, p. 3]", "other"], expected, k=5) == 1.0

    # Relevant item at rank 2 -> 0.5
    assert compute_mrr_at_k(["a", "[ml_systems_notes.pdf, p. 3]", "b"], expected, k=5) == 0.5

    # Relevant item at rank 5 -> 0.2
    assert math.isclose(
        compute_mrr_at_k(["a", "b", "c", "d", "[ml_systems_notes.pdf, p. 3]"], expected, k=5),
        0.2,
    )

    # Relevant item at rank 6 (outside k=5) -> 0.0
    assert (
        compute_mrr_at_k(
            ["a", "b", "c", "d", "e", "[ml_systems_notes.pdf, p. 3]"],
            expected,
            k=5,
        )
        == 0.0
    )

    # No relevant item -> 0.0
    assert compute_mrr_at_k(["a", "b", "c"], expected, k=5) == 0.0

    # Empty expected set -> 0.0
    assert compute_mrr_at_k(["a", "b"], set(), k=5) == 0.0

