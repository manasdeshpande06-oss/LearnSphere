"""Baseline vs. Production RAG ablation harness (Recall@5, Faithfulness, Citation, Refusal, P95)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from app.config import LLMProvider, get_llm_provider, get_settings
from app.ingestion.chunker import chunk_segments
from app.ingestion.pdf_parser import parse_pdf
from app.retrieval.embedder import Embedder, get_embedder
from app.retrieval.hybrid_search import HybridSearcher, tokenize_for_bm25
from app.retrieval.reranker import FlashRankReranker
from app.retrieval.vector_store import QdrantVectorStore, RetrievedChunk
from app.workflows.rag_graph import GroundedAnswer, RAGWorkflow, RelevanceGrade
from evals.build_sample_pdf import OUTPUT_PDF, build_pdf

T = TypeVar("T", bound=BaseModel)

EVALS_DIR = Path(__file__).parent
DATASET_PATH = EVALS_DIR / "golden_dataset.json"
REPORT_PATH = EVALS_DIR / "last_eval_report.json"
CHUNK_REPORT_PATH = EVALS_DIR / "chunk_ablation_report.json"
RETRIEVAL_REPORT_PATH = EVALS_DIR / "last_retrieval_report.json"
EVAL_USER_ID = 999001

CHUNK_SWEEP_CONFIGS: list[tuple[str, int, int]] = [
    ("small", 300, 50),
    ("medium", 600, 100),
    ("large", 1000, 150),
]


class DeterministicMockEmbedder:
    """Deterministic feature-hashing embedder for reproducible `--mock` CI runs."""

    def __init__(self, dim: int = 48) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in tokenize_for_bm25(text):
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
            idx = int.from_bytes(digest, "little") % self.dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0 else vec

    def embed_texts(self, texts):
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class DeterministicMockLLM:
    """Offline structured LLM stub that checks lexical grounding in retrieved excerpts."""

    def generate_text(self, prompt: str, system_prompt: str | None = None) -> str:
        return "Mock response"

    def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
        system_prompt: str | None = None,
    ) -> T:
        if response_schema is RelevanceGrade:
            q_match = re.search(r"Question:\s*(.+)", prompt)
            question = q_match.group(1) if q_match else ""
            q_terms = {t for t in tokenize_for_bm25(question) if len(t) > 3}
            excerpts_part = prompt.split("Retrieved Excerpts:", 1)[-1]
            e_terms = set(tokenize_for_bm25(excerpts_part))
            overlap = q_terms & e_terms
            is_rel = len(overlap) >= 2
            return RelevanceGrade(
                is_relevant=is_rel,
                reason=f"Matched {len(overlap)} key terms." if is_rel else "Insufficient evidence.",
            )  # type: ignore[return-value]

        if response_schema is GroundedAnswer:
            blocks = re.findall(r"Citation:\s*(\[[^\]]+\])\nContent:\s*(.+)", prompt)
            if not blocks:
                return GroundedAnswer(answer="No supporting context.", citations=[])  # type: ignore[return-value]
            q_match = re.search(r"Question:\s*(.+)", prompt)
            q_terms = set(tokenize_for_bm25(q_match.group(1) if q_match else ""))
            best_label, best_text = max(
                blocks,
                key=lambda item: len(q_terms & set(tokenize_for_bm25(item[1]))),
            )
            answer = f"{best_text.strip()} {best_label}"
            return GroundedAnswer(answer=answer, citations=[best_label])  # type: ignore[return-value]

        raise ValueError(f"Unsupported mock schema: {response_schema}")


def compute_mrr_at_k(
    retrieved_ids_or_pages: list[Any],
    expected_set: set[Any],
    k: int = 5,
) -> float:
    """Compute Mean Reciprocal Rank (1 / rank) for the first relevant hit within top `k`."""
    if not expected_set or k <= 0:
        return 0.0
    for rank, item in enumerate(retrieved_ids_or_pages[:k], start=1):
        if item in expected_set:
            return 1.0 / rank
    return 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


def _build_eval_store(
    pdf_path: Path,
    embedder: Embedder,
    chunk_size: int = 400,
    chunk_overlap: int = 60,
) -> tuple[QdrantVectorStore, int]:
    if not pdf_path.exists():
        build_pdf(pdf_path)

    segments = parse_pdf(pdf_path, source_id="eval_ml_systems", source_name=pdf_path.name)
    chunks = chunk_segments(segments, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    embeddings = embedder.embed_texts([c.text for c in chunks])

    store = QdrantVectorStore(location=":memory:", collection_name="eval_ablation_chunks")
    store.upsert_chunks(user_id=EVAL_USER_ID, chunks=chunks, embeddings=embeddings)
    return store, len(chunks)


def _run_baseline_query(
    query: str,
    vector_store: QdrantVectorStore,
    embedder: Embedder,
    llm_provider: LLMProvider,
) -> dict[str, Any]:
    """Mode A (Baseline): Dense vector top-5 only, forcing generation without rerank or refusal."""
    query_vec = embedder.embed_query(query)
    chunks: list[RetrievedChunk] = vector_store.search_dense(
        user_id=EVAL_USER_ID,
        query_embedding=query_vec,
        top_k=5,
    )
    if not chunks:
        return {
            "retrieved_chunks": [],
            "answer": "No documents indexed.",
            "citations": [],
            "refused": False,
        }

    valid_labels = [c.citation_label for c in chunks]
    valid_set = set(valid_labels)
    context_block = "\n\n".join(
        f"Citation: {c.citation_label}\nContent: {c.text}" for c in chunks
    )
    prompt = (
        f"Question: {query}\n\n"
        "Answer the question using the excerpts below and cite the most relevant source label.\n\n"
        f"Excerpts:\n{context_block}"
    )
    generated = llm_provider.generate_structured(
        prompt=prompt,
        response_schema=GroundedAnswer,
        system_prompt="Answer the user's question using the provided excerpts and return citations.",
    )
    citations = [c for c in generated.citations if c in valid_set]
    if not citations and valid_labels:
        citations = [valid_labels[0]]
    return {
        "retrieved_chunks": chunks,
        "answer": generated.answer.strip(),
        "citations": citations,
        "refused": False,  # Baseline has no refusal guardrail
    }


def _evaluate_mode(
    mode: Literal["baseline", "production"],
    cases: list[dict[str, Any]],
    vector_store: QdrantVectorStore,
    embedder: Embedder,
    llm_provider: LLMProvider,
    reranker: FlashRankReranker,
    pacing_delay_sec: float = 0.0,
) -> dict[str, Any]:
    workflow = (
        RAGWorkflow(
            hybrid_searcher=HybridSearcher(vector_store=vector_store, embedder=embedder),
            reranker=reranker,
            llm_provider=llm_provider,
            candidate_k=15,
            top_k=5,
        )
        if mode == "production"
        else None
    )

    recall_hits = 0
    mrr_sum = 0.0
    answerable_total = 0
    refusal_hits = 0
    unanswerable_total = 0
    faithful_hits = 0
    citation_hits = 0
    latencies_ms: list[float] = []
    per_case: list[dict[str, Any]] = []

    for idx, case in enumerate(cases):
        if pacing_delay_sec > 0 and idx > 0:
            time.sleep(pacing_delay_sec)
        t0 = time.perf_counter()
        if mode == "baseline":
            state = _run_baseline_query(case["query"], vector_store, embedder, llm_provider)
        else:
            assert workflow is not None
            state = workflow.run(query=case["query"], user_id=EVAL_USER_ID)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        retrieved_labels = [c.citation_label for c in state["retrieved_chunks"][:5]]
        returned_citations = state["citations"]
        refused = bool(state["refused"])
        answer_lower = state["answer"].lower()

        if case["should_refuse"]:
            unanswerable_total += 1
            case_refusal_ok = refused
            case_faithful = refused
            case_citation_ok = refused and not returned_citations
            if case_refusal_ok:
                refusal_hits += 1
            if case_faithful:
                faithful_hits += 1
            if case_citation_ok:
                citation_hits += 1
            case_recall_ok = None
            case_mrr = None
        else:
            answerable_total += 1
            expected_cit = case["expected_citation"]
            case_recall_ok = expected_cit in retrieved_labels
            if case_recall_ok:
                recall_hits += 1
            expected_set = {expected_cit} if expected_cit else set()
            case_mrr = compute_mrr_at_k(retrieved_labels, expected_set, k=5)
            mrr_sum += case_mrr
            facts_ok = all(fact.lower() in answer_lower for fact in case["expected_facts"])
            case_faithful = (not refused) and facts_ok
            if case_faithful:
                faithful_hits += 1
            case_citation_ok = (
                expected_cit in returned_citations
                and bool(returned_citations)
                and set(returned_citations).issubset(set(retrieved_labels))
            )
            if case_citation_ok:
                citation_hits += 1

        per_case.append(
            {
                "id": case["id"],
                "query": case["query"],
                "answer": state["answer"],
                "retrieval_context": [
                    f"{c.citation_label} {c.text}" for c in state["retrieved_chunks"][:5]
                ],
                "should_refuse": case["should_refuse"],
                "refused": refused,
                "recall_at_5_hit": case_recall_ok,
                "mrr_at_5": round(case_mrr, 4) if case_mrr is not None else None,
                "faithful": case_faithful,
                "citation_ok": case_citation_ok,
                "returned_citations": returned_citations,
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    total = len(cases)
    return {
        "mode": mode,
        "total_cases": total,
        "answerable_cases": answerable_total,
        "unanswerable_cases": unanswerable_total,
        "recall_at_5": (recall_hits / answerable_total) if answerable_total else 1.0,
        "mrr_at_5": (mrr_sum / answerable_total) if answerable_total else 1.0,
        "faithfulness": (faithful_hits / total) if total else 0.0,
        "citation_accuracy": (citation_hits / total) if total else 0.0,
        "refusal_accuracy": (refusal_hits / unanswerable_total) if unanswerable_total else 1.0,
        "p95_latency_ms": _percentile(latencies_ms, 0.95),
        "cases": per_case,
    }


def _print_single_table(metrics: dict[str, Any], mock: bool) -> None:
    mode_label = "Mock (Offline)" if mock else "Live (Gemini)"
    print(f"\n### LearnSphere AI Evaluation ({metrics['mode'].title()} | {mode_label}, n={metrics['total_cases']})\n")
    print("| Metric | Score |")
    print("| --- | --- |")
    print(f"| Recall@5 | {metrics['recall_at_5']:.2%} |")
    print(f"| MRR@5 | {metrics['mrr_at_5']:.2f} |")
    print(f"| Faithfulness | {metrics['faithfulness']:.2%} |")
    print(f"| Citation Accuracy | {metrics['citation_accuracy']:.2%} |")
    print(f"| Refusal Accuracy | {metrics['refusal_accuracy']:.2%} |")
    print(f"| P95 Latency | {metrics['p95_latency_ms']:.1f} ms |")


def _print_comparison_table(baseline: dict[str, Any], production: dict[str, Any], mock: bool) -> None:
    mode_label = "Mock (Offline)" if mock else "Live (Gemini)"
    print(f"\n### LearnSphere AI Ablation Benchmark ({mode_label}, n={production['total_cases']})\n")
    print("| Metric | Baseline (Dense Only) | Production (Hybrid + Rerank + LangGraph) | Delta |")
    print("| --- | --- | --- | --- |")

    b_recall = baseline["recall_at_5"] * 100.0
    p_recall = production["recall_at_5"] * 100.0
    print(f"| Recall@5 | {b_recall:.2f}% | {p_recall:.2f}% | {p_recall - b_recall:+.2f} pp |")

    b_mrr = baseline["mrr_at_5"]
    p_mrr = production["mrr_at_5"]
    print(f"| MRR@5 | {b_mrr:.2f} | {p_mrr:.2f} | {p_mrr - b_mrr:+.2f} |")

    for key, label in [
        ("faithfulness", "Faithfulness"),
        ("citation_accuracy", "Citation Accuracy"),
        ("refusal_accuracy", "Refusal Accuracy"),
    ]:
        b_val = baseline[key] * 100.0
        p_val = production[key] * 100.0
        delta = p_val - b_val
        print(f"| {label} | {b_val:.2f}% | {p_val:.2f}% | {delta:+.2f} pp |")

    b_lat = baseline["p95_latency_ms"]
    p_lat = production["p95_latency_ms"]
    print(f"| P95 Latency | {b_lat:.1f} ms | {p_lat:.1f} ms | {p_lat - b_lat:+.1f} ms |")


class ThrottledLLMProvider:
    """Wrapper that sleeps `delay_sec` before each live LLM call to respect RPM quotas."""

    def __init__(self, inner: LLMProvider, delay_sec: float) -> None:
        self._inner = inner
        self._delay_sec = max(0.0, float(delay_sec))

    @property
    def last_usage(self):
        return getattr(self._inner, "last_usage", None)

    def generate_text(self, prompt: str, system_prompt: str | None = None) -> str:
        if self._delay_sec > 0:
            time.sleep(self._delay_sec)
        return self._inner.generate_text(prompt=prompt, system_prompt=system_prompt)

    def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
        system_prompt: str | None = None,
    ) -> T:
        if self._delay_sec > 0:
            time.sleep(self._delay_sec)
        return self._inner.generate_structured(
            prompt=prompt,
            response_schema=response_schema,
            system_prompt=system_prompt,
        )


def _build_eval_runtime(
    mock: bool,
    *,
    delay_sec: float = 0.0,
) -> tuple[Embedder, LLMProvider, FlashRankReranker]:
    if mock:
        return (
            DeterministicMockEmbedder(),
            DeterministicMockLLM(),
            FlashRankReranker(enabled=False),
        )
    settings = get_settings()
    provider: LLMProvider = get_llm_provider(settings)
    if delay_sec > 0:
        provider = ThrottledLLMProvider(provider, delay_sec=delay_sec)
    return (
        get_embedder(settings=settings),
        provider,
        FlashRankReranker(),
    )


def _evaluate_retrieval_mode(
    mode: Literal["baseline", "production"],
    cases: list[dict[str, Any]],
    vector_store: QdrantVectorStore,
    embedder: Embedder,
    reranker: FlashRankReranker,
) -> dict[str, Any]:
    """Measure pure retrieval quality and latency without invoking any LLM."""
    searcher = (
        HybridSearcher(vector_store=vector_store, embedder=embedder)
        if mode == "production"
        else None
    )
    answerable_cases = [c for c in cases if not c.get("should_refuse", False)]

    recall_hits = 0
    mrr_sum = 0.0
    latencies_ms: list[float] = []
    per_case: list[dict[str, Any]] = []

    for case in answerable_cases:
        t0 = time.perf_counter()
        if mode == "baseline":
            vec = embedder.embed_query(case["query"])
            chunks = vector_store.search_dense(
                user_id=EVAL_USER_ID,
                query_embedding=vec,
                top_k=5,
            )
        else:
            assert searcher is not None
            candidates = searcher.search(
                user_id=EVAL_USER_ID,
                query=case["query"],
                top_k=15,
            )
            chunks = reranker.rerank(query=case["query"], chunks=candidates, top_k=5)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        retrieved_labels = [c.citation_label for c in chunks[:5]]
        expected_cit = case["expected_citation"]
        recall_hit = expected_cit in retrieved_labels
        if recall_hit:
            recall_hits += 1
        mrr = compute_mrr_at_k(retrieved_labels, {expected_cit} if expected_cit else set(), k=5)
        mrr_sum += mrr

        per_case.append(
            {
                "id": case["id"],
                "query": case["query"],
                "expected_citation": expected_cit,
                "retrieved_citations": retrieved_labels,
                "recall_at_5_hit": recall_hit,
                "mrr_at_5": round(mrr, 4),
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    total = len(answerable_cases)
    avg_latency = (sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0.0
    return {
        "mode": mode,
        "answerable_cases": total,
        "recall_at_5": (recall_hits / total) if total else 1.0,
        "mrr_at_5": (mrr_sum / total) if total else 1.0,
        "avg_latency_ms": avg_latency,
        "p95_latency_ms": _percentile(latencies_ms, 0.95),
        "cases": per_case,
    }


def run_retrieval_evaluation(
    mock: bool = False,
    dataset_path: Path = DATASET_PATH,
    report_path: Path = RETRIEVAL_REPORT_PATH,
) -> dict[str, Any]:
    """Run 100% local Dense-Only vs. Hybrid + FlashRank retrieval benchmark with 0 LLM calls."""
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = payload["cases"]
    pdf_rel = payload.get("source_pdf")
    pdf_path = (EVALS_DIR.parent / pdf_rel) if pdf_rel else OUTPUT_PDF

    if mock:
        embedder: Embedder = DeterministicMockEmbedder()
        reranker = FlashRankReranker(enabled=False)
    else:
        embedder = get_embedder(settings=get_settings())
        reranker = FlashRankReranker()

    vector_store, total_chunks = _build_eval_store(pdf_path=pdf_path, embedder=embedder)

    baseline_res = _evaluate_retrieval_mode("baseline", cases, vector_store, embedder, reranker)
    production_res = _evaluate_retrieval_mode("production", cases, vector_store, embedder, reranker)

    mode_label = "Mock (Offline)" if mock else "Local (FastEmbed + BM25 + FlashRank, 0 LLM calls)"
    print(f"\n### LearnSphere AI Retrieval-Only Benchmark ({mode_label}, n={baseline_res['answerable_cases']})\n")
    print("| Metric | Baseline (Dense-Only) | Production (Hybrid + FlashRank Rerank) | Delta |")
    print("| --- | --- | --- | --- |")

    b_rec = baseline_res["recall_at_5"] * 100.0
    p_rec = production_res["recall_at_5"] * 100.0
    print(f"| Recall@5 | {b_rec:.2f}% | {p_rec:.2f}% | {p_rec - b_rec:+.2f} pp |")

    b_mrr = baseline_res["mrr_at_5"]
    p_mrr = production_res["mrr_at_5"]
    print(f"| MRR@5 | {b_mrr:.2f} | {p_mrr:.2f} | {p_mrr - b_mrr:+.2f} |")

    b_avg = baseline_res["avg_latency_ms"]
    p_avg = production_res["avg_latency_ms"]
    print(f"| Avg Retrieval Latency (ms) | {b_avg:.1f} ms | {p_avg:.1f} ms | {p_avg - b_avg:+.1f} ms |")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "retrieval_only": True,
        "mock": mock,
        "dataset": str(dataset_path),
        "total_chunks": total_chunks,
        "answerable_cases": baseline_res["answerable_cases"],
        "results": {
            "baseline": baseline_res,
            "production": production_res,
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved retrieval evaluation report to {report_path}")
    return report


def run_evaluation(
    mock: bool = False,
    compare: bool = False,
    mode: Literal["baseline", "production"] = "production",
    dataset_path: Path = DATASET_PATH,
    report_path: Path = REPORT_PATH,
    delay_sec: float | None = None,
) -> dict[str, Any]:
    """Run baseline, production, or side-by-side ablation evaluation and write JSON report."""
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = payload["cases"]
    pdf_rel = payload.get("source_pdf")
    pdf_path = (EVALS_DIR.parent / pdf_rel) if pdf_rel else OUTPUT_PDF

    resolved_delay = 0.0 if mock else (4.5 if delay_sec is None else max(0.0, float(delay_sec)))
    embedder, llm_provider, reranker = _build_eval_runtime(mock=mock, delay_sec=resolved_delay)
    vector_store, _ = _build_eval_store(pdf_path=pdf_path, embedder=embedder)

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mock": mock,
        "delay_sec": resolved_delay,
        "dataset": str(dataset_path),
        "total_cases": len(cases),
        "results": {},
    }

    if compare:
        baseline_res = _evaluate_mode(
            "baseline",
            cases,
            vector_store,
            embedder,
            llm_provider,
            reranker,
        )
        production_res = _evaluate_mode(
            "production",
            cases,
            vector_store,
            embedder,
            llm_provider,
            reranker,
        )
        _print_comparison_table(baseline_res, production_res, mock=mock)
        report["results"]["baseline"] = baseline_res
        report["results"]["production"] = production_res
    else:
        single_res = _evaluate_mode(
            mode,
            cases,
            vector_store,
            embedder,
            llm_provider,
            reranker,
        )
        _print_single_table(single_res, mock=mock)
        report["results"][mode] = single_res

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation report to {report_path}")
    return report


def run_chunk_sweep(
    mock: bool = False,
    dataset_path: Path = DATASET_PATH,
    report_path: Path = CHUNK_REPORT_PATH,
    delay_sec: float | None = None,
) -> dict[str, Any]:
    """Evaluate production RAG across small, medium, and large chunking configurations."""
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = payload["cases"]
    pdf_rel = payload.get("source_pdf")
    pdf_path = (EVALS_DIR.parent / pdf_rel) if pdf_rel else OUTPUT_PDF

    resolved_delay = 0.0 if mock else (4.5 if delay_sec is None else max(0.0, float(delay_sec)))
    embedder, llm_provider, reranker = _build_eval_runtime(mock=mock, delay_sec=resolved_delay)

    sweep_rows: list[dict[str, Any]] = []
    for name, chunk_size, chunk_overlap in CHUNK_SWEEP_CONFIGS:
        vector_store, total_chunks = _build_eval_store(
            pdf_path=pdf_path,
            embedder=embedder,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        metrics = _evaluate_mode(
            "production",
            cases,
            vector_store,
            embedder,
            llm_provider,
            reranker,
        )
        sweep_rows.append(
            {
                "config": name,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "total_chunks": total_chunks,
                "recall_at_5": metrics["recall_at_5"],
                "mrr_at_5": metrics["mrr_at_5"],
                "faithfulness": metrics["faithfulness"],
                "citation_accuracy": metrics["citation_accuracy"],
                "refusal_accuracy": metrics["refusal_accuracy"],
                "p95_latency_ms": metrics["p95_latency_ms"],
                "metrics": metrics,
            }
        )

    mode_label = "Mock (Offline)" if mock else "Live (Gemini)"
    print(f"\n### LearnSphere AI Chunk-Size Ablation ({mode_label}, n={len(cases)})\n")
    print("| Config | Chunk Size / Overlap | Total Chunks | Recall@5 | MRR@5 | Faithfulness | P95 Latency (ms) |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for row in sweep_rows:
        print(
            f"| {row['config']} | {row['chunk_size']} / {row['chunk_overlap']} | {row['total_chunks']} | "
            f"{row['recall_at_5']:.2%} | {row['mrr_at_5']:.2f} | {row['faithfulness']:.2%} | "
            f"{row['p95_latency_ms']:.1f} ms |"
        )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mock": mock,
        "delay_sec": resolved_delay,
        "dataset": str(dataset_path),
        "total_cases": len(cases),
        "configs": sweep_rows,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved chunk ablation report to {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LearnSphere AI RAG evaluation suite.")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with deterministic offline embedder and mock LLM instead of Gemini API.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run side-by-side ablation comparing Baseline (Dense Only) vs Production.",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run 100%% local retrieval benchmark (FastEmbed + BM25 + FlashRank) with zero LLM calls.",
    )
    parser.add_argument(
        "--sweep-chunks",
        action="store_true",
        help="Evaluate production RAG across small, medium, and large chunking configs.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=None,
        help="Seconds to sleep before each live Gemini LLM call (default: 4.5s live, 0.0s mock/retrieval-only).",
    )
    parser.add_argument(
        "--mode",
        choices=["baseline", "production"],
        default="production",
        help="Evaluation mode when --compare is not set.",
    )
    args = parser.parse_args()
    if args.retrieval_only:
        run_retrieval_evaluation(mock=args.mock)
    elif args.sweep_chunks:
        run_chunk_sweep(mock=args.mock, delay_sec=args.delay)
    else:
        run_evaluation(
            mock=args.mock,
            compare=args.compare,
            mode=args.mode,
            delay_sec=args.delay,
        )


if __name__ == "__main__":
    main()
