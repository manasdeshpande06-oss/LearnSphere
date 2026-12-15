"""Deterministically generate a 10-page CS/ML technical study PDF for RAG evaluation."""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz

OUTPUT_PDF = Path(__file__).parent / "sample_corpus" / "ml_systems_notes.pdf"

PAGES: list[tuple[str, str]] = [
    (
        "1. Optimization: Gradient Descent & AdamW",
        (
            "Stochastic Gradient Descent (SGD) updates parameters theta_t+1 = theta_t - eta * grad L(theta_t), "
            "where eta is the learning rate. Momentum accelerates convergence along consistent directions using "
            "an exponential moving average of gradients v_t = beta * v_t-1 + (1 - beta) * g_t with typical beta = 0.9.\n\n"
            "Adam combines first-moment (m_t, beta1 = 0.9) and second-moment (v_t, beta2 = 0.999) estimates with "
            "bias correction m_hat = m_t / (1 - beta1^t) and epsilon = 1e-8 for numerical stability. "
            "However, standard L2 regularization inside Adam couples weight decay with adaptive gradient scaling.\n\n"
            "AdamW (Loshchilov & Hutter, 2019) decouples weight decay from the adaptive gradient update: "
            "theta_t+1 = theta_t - eta * (m_hat / (sqrt(v_hat) + epsilon) + lambda * theta_t). "
            "Decoupled weight decay lambda (commonly 0.01 to 0.1) improves generalization in transformer pretraining, "
            "especially when paired with cosine learning rate decay and linear warmup over the first 2000 steps."
        ),
    ),
    (
        "2. Transformer Self-Attention & Rotary Position Embeddings (RoPE)",
        (
            "Scaled Dot-Product Attention computes Attention(Q, K, V) = softmax((Q * K^T) / sqrt(d_k)) * V. "
            "Dividing by sqrt(d_k) prevents dot-product magnitudes from pushing softmax into regions with "
            "vanishingly small gradients when head dimension d_k is large (for example d_k = 64 or 128).\n\n"
            "Multi-Head Attention projects queries, keys, and values into h parallel subspaces (e.g., h = 32 heads) "
            "so the model can jointly attend to syntactic and semantic relationships across positions.\n\n"
            "Rotary Position Embeddings (RoPE) encode relative positions by rotating query and key vectors in 2D "
            "complex planes by angle m * theta_i, where m is token index and theta_i = 10000^(-2i / d). "
            "Because (R_m q)^T (R_n k) = q^T R_(n-m) k, the inner product depends purely on the relative offset (n - m), "
            "enabling cleaner length extrapolation than absolute sinusoidal embeddings. Grouped-Query Attention (GQA) "
            "further shrinks KV-cache memory by sharing key/value heads across multiple query head groups."
        ),
    ),
    (
        "3. Retrieval-Augmented Generation (RAG) & Reciprocal Rank Fusion",
        (
            "Dense bi-encoder embeddings capture semantic paraphrases effectively, whereas sparse lexical algorithms "
            "like BM25Okapi excel at exact acronym, identifier, and formula matching (such as RRF, AdamW, or error codes). "
            "BM25 scores term frequency with length normalization parameters k1 = 1.5 and b = 0.75.\n\n"
            "Reciprocal Rank Fusion (RRF) merges heterogeneous ranked lists without requiring score calibration: "
            "RRF_score(d) = sum_{r in R} 1 / (k + rank_r(d)), where k = 60 is the standard smoothing constant that "
            "dampens outlier ranks. A document ranked highly by both dense Qdrant cosine search and BM25 receives "
            "combined support.\n\n"
            "Because bi-encoders embed queries and passages independently, a cross-encoder reranker such as FlashRank "
            "(ms-marco-MiniLM-L-12-v2) evaluates query-passage pairs jointly via full self-attention to boost precision@5. "
            "Finally, a stateful relevance grader routes unsupported queries to an explicit refusal node to eliminate hallucination."
        ),
    ),
    (
        "4. Model Quantization & LoRA Fine-Tuning",
        (
            "Post-training quantization reduces model memory footprint by mapping FP16 weights to INT8 or INT4 representations. "
            "Absmax quantization scales a tensor by s = 127 / max(|X|) for symmetric 8-bit integers, while group-wise "
            "NF4 (4-bit NormalFloat) exploits the roughly Gaussian distribution of pretrained weights using block size 64.\n\n"
            "Low-Rank Adaptation (LoRA) freezes pretrained weights W_0 in R^(d x k) and injects trainable rank-decomposition "
            "matrices B * A where B in R^(d x r) and A in R^(r x k) with rank r << min(d, k) (typically r = 8 or 16). "
            "The forward pass becomes h = W_0 * x + (alpha / r) * B * A * x, reducing trainable parameters by over 99%.\n\n"
            "QLoRA combines 4-bit NF4 frozen base weights with double quantization of scaling constants and paged optimizers "
            "in BF16 compute precision, allowing a 65B-parameter model to fine-tune on a single 48GB GPU without sacrificing "
            "16-bit downstream task accuracy."
        ),
    ),
    (
        "5. Distributed Training: DDP, Pipeline Parallelism & ZeRO",
        (
            "Distributed Data Parallel (DDP) replicates the full model on each GPU, processes distinct mini-batches, and "
            "synchronizes gradients using Ring AllReduce with communication volume proportional to 2 * (N - 1) / N * Psi. "
            "However, DDP stores redundant copies of optimizer states, gradients, and parameters on every rank.\n\n"
            "DeepSpeed ZeRO (Zero Redundancy Optimizer) eliminates memory redundancy across three stages: "
            "ZeRO-1 shards optimizer states (saving 4x memory for Adam FP32 states), ZeRO-2 additionally shards gradients, "
            "and ZeRO-3 (and PyTorch FSDP) shards model parameters themselves, gathering weights on-demand via AllGather "
            "before forward/backward layers and freeing them immediately afterward.\n\n"
            "When a single layer exceeds one GPU's VRAM, Tensor Parallelism (Megatron-LM) splits MLP and attention matrices "
            "column-wise and row-wise across fast NVLink interconnects, while Pipeline Parallelism (GPipe / 1F1B) partitions "
            "sequential layers across nodes using micro-batches to minimize pipeline bubble overhead."
        ),
    ),
    (
        "6. Retrieval & Ranking Evaluation Metrics (Recall@K, MRR, NDCG)",
        (
            "Offline RAG evaluation separates retrieval quality from generator faithfulness. "
            "Recall@K measures the fraction of relevant target passages retrieved within the top K candidates; "
            "for example, Recall@5 = 0.92 indicates 92% of queries surface the supporting chunk in the top 5.\n\n"
            "Mean Reciprocal Rank (MRR) evaluates single-target ranking position using MRR = (1 / |Q|) * sum(1 / rank_i), "
            "heavily rewarding putting the first correct passage at rank 1 rather than rank 4.\n\n"
            "Normalized Discounted Cumulative Gain (NDCG@K) handles graded relevance labels rel_i in {0, 1, 2, 3}: "
            "DCG@K = sum_{i=1..K} (2^rel_i - 1) / log2(i + 1), normalized by Ideal DCG (IDCG@K). "
            "For generation quality, Faithfulness checks whether every claim is entailed by retrieved context, "
            "Citation Accuracy verifies exact source-page labels, and P95 Latency tracks tail response time at the 95th percentile."
        ),
    ),
    (
        "7. Relational Databases: B+Trees, WAL & SQL Indexing",
        (
            "PostgreSQL and SQLite store secondary indexes primarily as balanced B+Trees where all row pointers (TIDs or "
            "primary keys) reside in leaf nodes linked sequentially for fast range scans (`BETWEEN`, `<`, `>`). "
            "With a branching factor of ~500 per 8KB page, a 3-level B+Tree indexes over 100 million keys in 3 page reads.\n\n"
            "Composite indexes follow the leftmost prefix rule: an index on `(user_id, created_at)` accelerates queries "
            "filtering on `user_id` alone or `(user_id, created_at)`, but cannot accelerate a filter on `created_at` alone. "
            "Covering indexes (`INCLUDE` columns in PostgreSQL) allow Index-Only Scans without fetching heap pages.\n\n"
            "Durability relies on Write-Ahead Logging (WAL): modifications are appended sequentially to the WAL before "
            "dirty buffer pool pages are flushed to disk, ensuring ACID crash recovery and supporting MVCC snapshot isolation "
            "so concurrent readers never block writers."
        ),
    ),
    (
        "8. Distributed Systems: CAP Theorem, PACELC & Raft Consensus",
        (
            "Brewer's CAP Theorem states that in the presence of a network partition (P), a distributed data store must "
            "choose between linearizable Consistency (C) and 100% Availability (A) for non-failing nodes. "
            "Abadi's PACELC extension notes that even when there is no partition (E), systems trade off Latency (L) vs. Consistency (C).\n\n"
            "Raft achieves consensus through leader election, log replication, and safety invariants using randomized "
            "election timeouts (typically 150ms to 300ms) to avoid split votes. A log entry is committed once replicated "
            "to a strict majority quorum of floor(N / 2) + 1 nodes (e.g., 3 out of 5 nodes).\n\n"
            "Dynamo-style AP stores instead favor availability via sloppy quorums (W + R > N for strong read-your-writes "
            "overlap), hinted handoff, and vector clocks or CRDTs to reconcile concurrent conflicting writes asynchronously."
        ),
    ),
    (
        "9. FastAPI ASGI Concurrency & Event Loop Hygiene",
        (
            "FastAPI runs on ASGI servers like Uvicorn powered by an asyncio event loop (uvloop on Linux/macOS). "
            "Route handlers declared with `async def` execute directly on the single-threaded event loop and must ONLY "
            "await non-blocking I/O (such as `httpx.AsyncClient` or asyncpg); calling blocking synchronous SDKs inside "
            "`async def` stalls all concurrent requests.\n\n"
            "Conversely, route handlers declared with plain `def` (such as synchronous SQLAlchemy ORM queries or CPU-bound "
            "PyMuPDF parsing) are automatically offloaded by FastAPI/Starlette to an AnyIO worker threadpool (default "
            "40 threads), keeping the main event loop responsive.\n\n"
            "Dependency injection via `Depends(...)` caches per-request dependencies cleanly within a request scope, "
            "while `yield` dependencies guarantee resource cleanup (like closing database sessions) even when exceptions occur."
        ),
    ),
    (
        "10. Docker Multi-Stage Builds & Container Hardening",
        (
            "Single-stage Python Docker images often bloat past 1.2GB when build compilers (`gcc`, `build-essential`) "
            "and wheel caches remain in the final layer. Multi-stage builds separate a `builder` stage that compiles "
            "wheels or virtual environments from a slim `runtime` stage (`python:3.12-slim`) copying only `/opt/venv` and app code.\n\n"
            "Layer ordering maximizes Docker build cache hits: copy `pyproject.toml` and install dependencies BEFORE "
            "copying `app/` source files, because application code changes far more frequently than package dependencies.\n\n"
            "Production hardening includes setting `PYTHONDONTWRITEBYTECODE=1` and `PYTHONUNBUFFERED=1`, excluding "
            "`.venv/`, `.env`, and `.git/` via `.dockerignore`, running as a non-root UID user (`USER appuser`), and "
            "exposing an HTTP `/health` endpoint for orchestrator readiness probes."
        ),
    ),
]


def build_pdf(output_path: Path = OUTPUT_PDF) -> Path:
    """Create the deterministic 10-page technical study PDF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for title, body in PAGES:
        page = doc.new_page(width=612, height=792)  # US Letter
        title_rect = fitz.Rect(54, 54, 558, 96)
        body_rect = fitz.Rect(54, 108, 558, 738)
        page.insert_textbox(
            title_rect,
            title,
            fontsize=15,
            fontname="helv",
            align=fitz.TEXT_ALIGN_LEFT,
        )
        page.insert_textbox(
            body_rect,
            body,
            fontsize=11,
            fontname="helv",
            align=fitz.TEXT_ALIGN_LEFT,
        )
    doc.save(str(output_path))
    doc.close()
    return output_path


if __name__ == "__main__":
    path = build_pdf()
    print(f"Generated {path} ({len(PAGES)} pages)")

