"""TTFT (Time-To-First-Token) vs. Total Response Latency benchmark for POST /api/query/stream."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.cache.query_cache import QueryCache
from app.db.database import get_db, init_db
from app.dependencies import (
    get_embedder,
    get_llm,
    get_query_cache,
    get_reranker,
    get_tracer,
    get_vector_store,
)
from app.main import create_app
from app.observability.tracing import RAGTracer
from evals.build_sample_pdf import OUTPUT_PDF
from evals.run_evals import DATASET_PATH, _build_eval_runtime, _build_eval_store


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


def run_ttft_benchmark(mock: bool = False, num_queries: int = 10) -> dict[str, Any]:
    """Stream `num_queries` through POST /api/query/stream and report TTFT vs Total Latency."""
    payload = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    queries = [c["query"] for c in payload["cases"] if not c["should_refuse"]][:num_queries]

    embedder, llm_provider, reranker = _build_eval_runtime(mock=mock)
    vector_store, _ = _build_eval_store(pdf_path=OUTPUT_PDF, embedder=embedder)

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "ttft_bench.db"
        engine = create_engine(
            f"sqlite:///{db_path}",
            connect_args={"check_same_thread": False},
        )
        init_db(engine)
        TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

        app = create_app()

        def override_get_db():
            db = TestingSessionLocal()
            try:
                yield db
            finally:
                db.close()

        # Benchmark runs with user_id=1 (demo user created below matches eval store user_id)
        cache = QueryCache(ttl_seconds=600.0, max_size=256)
        tracer = RAGTracer(public_key="", secret_key="")

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_vector_store] = lambda: vector_store
        app.dependency_overrides[get_embedder] = lambda: embedder
        app.dependency_overrides[get_reranker] = lambda: reranker
        app.dependency_overrides[get_llm] = lambda: llm_provider
        app.dependency_overrides[get_query_cache] = lambda: cache
        app.dependency_overrides[get_tracer] = lambda: tracer

        ttft_ms_list: list[float] = []
        total_ms_list: list[float] = []

        with TestClient(app) as client:
            demo_res = client.post("/api/auth/demo")
            assert demo_res.status_code == 200
            token = demo_res.json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            for query in queries:
                t0 = time.perf_counter()
                first_token_ms: float | None = None
                total_ms: float | None = None

                with client.stream(
                    "POST",
                    "/api/query/stream",
                    headers=headers,
                    json={"query": query},
                ) as resp:
                    assert resp.status_code == 200
                    for raw_line in resp.iter_lines():
                        line = raw_line.strip()
                        if not line.startswith("data:"):
                            continue
                        evt = json.loads(line[5:].strip())
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        if evt.get("type") == "token" and first_token_ms is None:
                            first_token_ms = elapsed_ms
                        elif evt.get("type") == "done":
                            if first_token_ms is None:
                                first_token_ms = elapsed_ms
                            total_ms = elapsed_ms

                if first_token_ms is not None and total_ms is not None:
                    ttft_ms_list.append(first_token_ms)
                    total_ms_list.append(total_ms)

        app.dependency_overrides.clear()
        engine.dispose()

    p50_ttft = _percentile(ttft_ms_list, 0.50)
    p95_ttft = _percentile(ttft_ms_list, 0.95)
    p50_total = _percentile(total_ms_list, 0.50)
    p95_total = _percentile(total_ms_list, 0.95)
    wait_reduction_p50 = ((p50_total - p50_ttft) / p50_total * 100.0) if p50_total > 0 else 0.0

    mode_label = "Mock (Offline)" if mock else "Live (Gemini)"
    print(f"\n### LearnSphere AI SSE Streaming TTFT Benchmark ({mode_label}, n={len(ttft_ms_list)})\n")
    print("| Metric | Value |")
    print("| --- | --- |")
    print(f"| Queries Streamed | {len(ttft_ms_list)} |")
    print(f"| P50 TTFT | {p50_ttft:.2f} ms |")
    print(f"| P95 TTFT | {p95_ttft:.2f} ms |")
    print(f"| P50 Total Response Latency | {p50_total:.2f} ms |")
    print(f"| P95 Total Response Latency | {p95_total:.2f} ms |")
    print(f"| Perceived Wait-Time Reduction (P50) | {wait_reduction_p50:.2f}% |")

    return {
        "queries": len(ttft_ms_list),
        "p50_ttft_ms": p50_ttft,
        "p95_ttft_ms": p95_ttft,
        "p50_total_ms": p50_total,
        "p95_total_ms": p95_total,
        "perceived_wait_reduction_pct": wait_reduction_p50,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SSE Time-To-First-Token (TTFT).")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with deterministic offline embedder and mock LLM.",
    )
    parser.add_argument(
        "--queries",
        type=int,
        default=10,
        help="Number of streaming queries to run (default: 10).",
    )
    args = parser.parse_args()
    run_ttft_benchmark(mock=args.mock, num_queries=args.queries)


if __name__ == "__main__":
    main()

