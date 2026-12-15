"""Replay benchmark measuring QueryCache hit rate, latency speedup, and token cost savings."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from app.cache.query_cache import QueryCache
from app.config import estimate_query_cost_usd, get_settings
from app.retrieval.hybrid_search import HybridSearcher
from app.workflows.rag_graph import RAGWorkflow
from evals.build_sample_pdf import OUTPUT_PDF
from evals.run_evals import DATASET_PATH, EVAL_USER_ID, _build_eval_runtime, _build_eval_store

_EXTRA_UNIQUE_QUERIES = [
    "Explain how Adam bias correction prevents early step underestimates.",
    "Why does Grouped-Query Attention reduce KV-cache memory overhead?",
    "How does BM25 handle length normalization across short and long chunks?",
    "What is the difference between absmax INT8 and 4-bit NF4 quantization?",
    "Why does DeepSpeed ZeRO-3 use AllGather before forward layers?",
    "When is NDCG@K preferred over binary Recall@K for ranking?",
    "Why can a composite index on (user_id, created_at) not speed up created_at alone?",
    "How do vector clocks or CRDTs reconcile writes in Dynamo-style AP stores?",
    "How many worker threads does Starlette's AnyIO pool use by default for def routes?",
    "What is the purpose of USER appuser and .dockerignore in production Docker builds?",
    "Explain cosine learning rate decay with linear warmup in AdamW pretraining.",
]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


def _mutate_casing_and_whitespace(query: str, variant_idx: int) -> str:
    mode = variant_idx % 3
    if mode == 0:
        return f"  {query.lower()}  "
    if mode == 1:
        return "   ".join(query.upper().split())
    return f"\t{query.swapcase()} "


def build_replay_workload(total_queries: int = 50, dataset_path: Path = DATASET_PATH) -> list[str]:
    """Build a workload with 70% unique queries and 30% normalized cache-hit repeats."""
    if total_queries <= 0:
        raise ValueError("total_queries must be positive.")

    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    seed_queries = [case["query"] for case in payload["cases"]] + list(_EXTRA_UNIQUE_QUERIES)

    unique_target = max(1, round(total_queries * 0.70))
    repeat_target = total_queries - unique_target

    unique_queries: list[str] = []
    idx = 0
    while len(unique_queries) < unique_target:
        base = seed_queries[idx % len(seed_queries)]
        if idx >= len(seed_queries):
            base = f"{base} (detail check #{idx - len(seed_queries) + 1})"
        unique_queries.append(base)
        idx += 1

    repeats = [
        _mutate_casing_and_whitespace(unique_queries[i % len(unique_queries)], i)
        for i in range(repeat_target)
    ]

    # Interleave repeats after initial unique queries so repeats always follow their seed.
    workload: list[str] = []
    repeat_idx = 0
    for pos, q in enumerate(unique_queries):
        workload.append(q)
        if repeat_idx < len(repeats) and (pos + 1) % 2 == 0:
            workload.append(repeats[repeat_idx])
            repeat_idx += 1
    while repeat_idx < len(repeats):
        workload.append(repeats[repeat_idx])
        repeat_idx += 1
    return workload[:total_queries]


def run_benchmark(mock: bool = False, total_queries: int = 50) -> dict[str, Any]:
    """Replay the workload against RAGWorkflow + QueryCache and print a Markdown report."""
    settings = get_settings()
    embedder, llm_provider, reranker = _build_eval_runtime(mock=mock)
    vector_store, _ = _build_eval_store(pdf_path=OUTPUT_PDF, embedder=embedder)

    workflow = RAGWorkflow(
        hybrid_searcher=HybridSearcher(vector_store=vector_store, embedder=embedder),
        reranker=reranker,
        llm_provider=llm_provider,
        candidate_k=15,
        top_k=5,
    )
    cache = QueryCache(ttl_seconds=600.0, max_size=256)
    workload = build_replay_workload(total_queries=total_queries)

    hit_latencies_ms: list[float] = []
    miss_latencies_ms: list[float] = []
    miss_costs_usd: list[float] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    hits = 0
    misses = 0

    for query in workload:
        t0 = time.perf_counter()
        cached = cache.get(EVAL_USER_ID, None, query)
        if cached is not None:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            hits += 1
            hit_latencies_ms.append(elapsed_ms)
            continue

        state = workflow.run(query=query, user_id=EVAL_USER_ID)
        cache.set(EVAL_USER_ID, None, query, state)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        misses += 1
        miss_latencies_ms.append(elapsed_ms)

        in_tok = int(state.get("prompt_tokens", 0))
        out_tok = int(state.get("completion_tokens", 0))
        total_prompt_tokens += in_tok
        total_completion_tokens += out_tok
        miss_costs_usd.append(
            estimate_query_cost_usd(
                in_tok,
                out_tok,
                settings.llm_input_cost_per_1m,
                settings.llm_output_cost_per_1m,
            )
        )

    hit_rate = (hits / total_queries) if total_queries else 0.0
    avg_miss_cost = (sum(miss_costs_usd) / misses) if misses else 0.0
    cost_per_1k_without_cache = avg_miss_cost * 1000.0
    cost_per_1k_with_cache = (sum(miss_costs_usd) / total_queries) * 1000.0 if total_queries else 0.0
    savings_pct = (
        ((cost_per_1k_without_cache - cost_per_1k_with_cache) / cost_per_1k_without_cache) * 100.0
        if cost_per_1k_without_cache > 0
        else 0.0
    )

    miss_p50 = _percentile(miss_latencies_ms, 0.50)
    miss_p95 = _percentile(miss_latencies_ms, 0.95)
    hit_p50 = _percentile(hit_latencies_ms, 0.50)
    hit_p95 = _percentile(hit_latencies_ms, 0.95)

    mode_label = "Mock (Offline)" if mock else "Live (Gemini)"
    print(f"\n### LearnSphere AI Cache & Token Cost Benchmark ({mode_label}, n={total_queries})\n")
    print("| Metric | Value |")
    print("| --- | --- |")
    print(f"| Total Queries | {total_queries} ({misses} misses / {hits} hits) |")
    print(f"| Cache Hit Rate | {hit_rate:.2%} |")
    print(f"| Cache Miss Latency (P50 / P95) | {miss_p50:.2f} ms / {miss_p95:.2f} ms |")
    print(f"| Cache Hit Latency (P50 / P95) | {hit_p50:.4f} ms / {hit_p95:.4f} ms |")
    print(f"| Total Tokens Consumed (With Cache) | {total_prompt_tokens:,} in / {total_completion_tokens:,} out |")
    print(f"| Est. Cost / 1k Queries (No Cache) | ${cost_per_1k_without_cache:.4f} |")
    print(f"| Est. Cost / 1k Queries (With Cache) | ${cost_per_1k_with_cache:.4f} |")
    print(f"| Projected Cost Savings | {savings_pct:.2f}% |")

    return {
        "total_queries": total_queries,
        "hits": hits,
        "misses": misses,
        "hit_rate": hit_rate,
        "miss_p50_ms": miss_p50,
        "miss_p95_ms": miss_p95,
        "hit_p50_ms": hit_p50,
        "hit_p95_ms": hit_p95,
        "cost_per_1k_without_cache_usd": cost_per_1k_without_cache,
        "cost_per_1k_with_cache_usd": cost_per_1k_with_cache,
        "savings_pct": savings_pct,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark QueryCache hit rate and LLM token cost savings.")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with deterministic offline embedder and mock LLM instead of Gemini API.",
    )
    parser.add_argument(
        "--queries",
        type=int,
        default=50,
        help="Total queries in the 70% unique / 30% repeat replay workload (default: 50).",
    )
    args = parser.parse_args()
    run_benchmark(mock=args.mock, total_queries=args.queries)


if __name__ == "__main__":
    main()

