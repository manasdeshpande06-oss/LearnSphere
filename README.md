# LearnSphere AI

**A Multi-Modal RAG & Active Recall Engine with Strict Provenance, Hybrid Search, and Refusal Guardrails.**

---

## Problem Statement

Students studying from dense PDF lecture notes and long YouTube lectures face two recurring bottlenecks:
1. **Unverified AI answers:** Standard LLM wrappers hallucinate or omit exact source locations when answering questions across multiple documents.
2. **Passive reading vs. retention:** Reading summaries creates an illusion of mastery, without systematically testing recall or tracking recurring weak topics.

LearnSphere AI solves both with a Python-first retrieval and assessment pipeline that enforces citation provenance on every chunk, refuses to answer when retrieved evidence is insufficient, and persists active recall quiz performance to a relational database.

---

## Architecture Overview

```text
React + Vite Client (frontend/)
        │  Bearer JWT (HS256)
        ▼
FastAPI Backend (app/main.py)
 ├── Auth (app/auth/security.py, app/api/auth.py)
 │    └── PyJWT (HS256) + Argon2 password hashing (pwdlib) + Demo account endpoint
 ├── Ingestion (app/ingestion/)
 │    ├── PyMuPDF (fitz) ──► page-aware PDF segments ([file.pdf, p. 3]) with size/page limits
 │    ├── 2-Tier YouTube ──► youtube-transcript-api captions OR Gemini multimodal video fallback ([video.yt, 04:15])
 │    └── tiktoken (cl100k_base) ──► 400-token chunks / 60-token overlap
 ├── Hybrid Retrieval & Reranking (app/retrieval/)
 │    ├── Local FastEmbed Embeddings (BAAI/bge-small-en-v1.5, 384 dims, default; optional gemini-embedding-2)
 │    ├── Qdrant (filtered by user_id & optional source_id)
 │    ├── Concurrent Dense + rank-bm25 (ThreadPoolExecutor) + RRF (k=60)
 │    └── FlashRank Cross-Encoder Reranker (ms-marco-MiniLM-L-12-v2, with RRF fallback)
 ├── Guardrails, Caching & Observability
 │    ├── Input Guardrail (app/guardrails/input_guard.py): max 1,000 chars + prompt-injection regex
 │    ├── TTL + LRU Query Cache (app/cache/query_cache.py): 600s TTL, invalidated on ingest
 │    └── Langfuse Tracer (app/observability/tracing.py): node spans with strict no-op fallback
 ├── Stateful Workflows (app/workflows/)
 │    ├── 4-Route Adaptive RAG: chitchat | global_study | followup_rewrite | factual
 │    │    └── retrieve ─► fast-path / grade_relevance ─► generate (verified citations) OR refuse
 │    └── Active Recall: SM-2 Flashcard deck + MCQ/short-answer generation & grading
 └── Relational Persistence (app/db/)
      └── SQLAlchemy (SQLite in dev / PostgreSQL required in production via DATABASE_URL)
          Tables: users, documents, study_sessions, quiz_attempts, weak_topics, study_plans, chat_messages, flashcards, recall_attempts
```

---

## Quickstart

### 1. Local Development

#### Backend (Python 3.11+)
```bash
# Create and activate a virtual environment (Python 3.12 recommended)
uv venv --python python3.12 .venv
source .venv/bin/activate

# Install application + test dependencies
uv pip install -e ".[dev]"

# Configure environment variables
cp .env.example .env
# Add your GEMINI_API_KEY and a 32+ byte JWT_SECRET in .env
# Optional observability: set LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST

# Run the FastAPI server
uvicorn app.main:app --reload --port 8000
```

#### Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`, navigate to `/getstarted`, and click **Try Demo Account** (or register a new account).

### 2. Docker Compose (FastAPI + PostgreSQL 16 + Qdrant)

```bash
cp .env.example .env
# Set GEMINI_API_KEY and JWT_SECRET in .env

docker-compose up --build
```

Services exposed:
- **FastAPI API & Swagger Docs:** `http://localhost:8000` (`/docs`, `/health`)
- **Qdrant Vector DB:** `http://localhost:6333`
- **PostgreSQL 16:** `localhost:5432`

---

## API Endpoints

All `/api/ingest/*`, `/api/query`, and `/api/recall/*` endpoints require an `Authorization: Bearer <token>` header.

| Method | Endpoint | Auth | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | Public | Health check returning `{"status": "ok", "service": "learnsphere-ai"}` |
| `GET` | `/health/ready` | Public | Readiness check returning DB, Qdrant, model load state, and Linux RSS MB |
| `POST` | `/api/auth/register` | Public | Register user (`email`, `password >= 6`), returns Bearer JWT |
| `POST` | `/api/auth/login` | Public | Authenticate user with Argon2 verification, returns Bearer JWT |
| `POST` | `/api/auth/demo` | Public | Provision an isolated demo session Bearer JWT |
| `GET` | `/api/auth/me` | Bearer JWT | Return authenticated user profile |
| `POST` | `/api/ingest/pdf` | Bearer JWT | Upload & index a PDF (`MAX_UPLOAD_MB=25`, `MAX_PDF_PAGES=150`) |
| `POST` | `/api/ingest/youtube` | Bearer JWT | Fetch & index a YouTube transcript (captions or Gemini video fallback) |
| `GET` | `/api/ingest/documents` | Bearer JWT | List ingested PDF/YouTube documents for the current user |
| `POST` | `/api/query` | Bearer JWT | Run Adaptive Hybrid RAG with relevance grading & citations |
| `POST` | `/api/query/stream` | Bearer JWT | SSE token-by-token RAG streaming with status & citation metadata |
| `POST` | `/api/recall/generate` | Bearer JWT | Generate SM-2 flashcard deck or MCQ/short-answer quiz from a source |
| `GET` | `/api/recall/due` | Bearer JWT | Fetch flashcards due for spaced-repetition review |
| `POST` | `/api/recall/review` | Bearer JWT | Submit SM-2 confidence rating (`again`/`hard`/`good`/`easy`) |
| `POST` | `/api/recall/grade` | Bearer JWT | Grade an answer against source text & persist `QuizAttempts` / `WeakTopics` |
| `GET` | `/api/dashboard/insights` | Bearer JWT | Return live user mastery, accuracy, due cards, and activity metrics |

---

## Evaluation Benchmarks

The ablation harness in [evals/run_evals.py](evals/run_evals.py) indexes the deterministic 10-page technical corpus ([ml_systems_notes.pdf](evals/sample_corpus/ml_systems_notes.pdf), generated by [build_sample_pdf.py](evals/build_sample_pdf.py)) and evaluates 30 queries (24 answerable + 6 out-of-scope refusal cases) from [evals/golden_dataset.json](evals/golden_dataset.json).

| Metric | Baseline (Dense Only) | Production (Hybrid + Rerank + LangGraph) |
| --- | --- | --- |
| Recall@5 | *Pending live run* | *Pending live run* |
| Faithfulness | *Pending live run* | *Pending live run* |
| Citation Accuracy | *Pending live run* | *Pending live run* |
| Refusal Accuracy | *Pending live run* | *Pending live run* |
| P95 Latency | *Pending live run* | *Pending live run* |

Run the live Baseline vs. Production ablation comparison (requires `GEMINI_API_KEY` in `.env`):
```bash
python evals/run_evals.py --compare
```

Run an offline pipeline smoke check (deterministic mock embedder & LLM):
```bash
python evals/run_evals.py --compare --mock
```

---

## CI/CD Quality Gates

Every push and pull request to `main` runs [.github/workflows/ci_evals.yml](.github/workflows/ci_evals.yml), executing the full `pytest` suite (including [tests/test_eval_gates.py](tests/test_eval_gates.py)), the 30-question mock ablation harness, and the Vite production build—100% offline with zero API keys required.

| Gate | Offline CI Threshold | Live DeepEval Threshold (`RUN_LIVE_EVALS=1`) |
| --- | --- | --- |
| Recall@5 | `>= 85%` | Enforced via `run_evals.py` |
| Faithfulness | `>= 85%` | DeepEval `FaithfulnessMetric >= 0.80` |
| Answer Relevancy | — | DeepEval `AnswerRelevancyMetric >= 0.80` |
| Citation Accuracy | `>= 85%` | Verified against retrieved chunks |
| Refusal Accuracy | `>= 65%` | `100%` refusal on out-of-scope cases |

Run offline CI gates locally:
```bash
.venv/bin/pytest -v
```

Run live Gemini + DeepEval LLM-as-a-judge gates:
```bash
RUN_LIVE_EVALS=1 GEMINI_API_KEY=<your-key> .venv/bin/pytest tests/test_eval_gates.py -v
```

---

## Cloud Deployment (Vercel + Render/Railway + Neon + Qdrant Cloud)

When `APP_ENV=production` is set, the backend enforces strict startup guards and requires persistent Postgres (`DATABASE_URL` cannot be `sqlite`), a strong 32+ character `JWT_SECRET`, `GEMINI_API_KEY`, and explicit `CORS_ORIGINS` (local Qdrant disk is ephemeral on Render free tier, so managed Qdrant Cloud is required for persistent vectors).

1. **Managed Postgres (Neon):** Create a Neon project and copy the SQLAlchemy connection string (`postgresql+psycopg2://...sslmode=require`) for `DATABASE_URL`.
2. **Vector Store (Qdrant Cloud):** Create a free-tier Qdrant Cloud cluster and record `QDRANT_URL` and `QDRANT_API_KEY`.
3. **Backend API (Render or Railway):**
   - Deploy directly from [render.yaml](render.yaml) (multi-stage [Dockerfile](Dockerfile) pre-bakes `BAAI/bge-small-en-v1.5`, FlashRank, and `cl100k_base`; `healthCheckPath: /health`).
   - Required production env vars: `APP_ENV=production`, `EMBEDDING_PROVIDER=local`, `GEMINI_API_KEY`, `DATABASE_URL`, `QDRANT_URL`, `QDRANT_API_KEY`, `JWT_SECRET` (32+ chars), and `CORS_ORIGINS=https://your-app.vercel.app` (comma-separated or JSON array).
   - Optional limits & demo settings: `MAX_UPLOAD_MB=25`, `MAX_PDF_PAGES=150`, `DEMO_SEED_SAMPLE=true`, `DEMO_TTL_HOURS=24`, `RATE_LIMIT_ENABLED=true`.
4. **Frontend Client (Vercel):**
   - Import the repository in Vercel with Root Directory set to `frontend` ([vercel.json](frontend/vercel.json) handles SPA route rewrites).
   - Set `VITE_API_URL=https://your-api.onrender.com/api` (documented in [frontend/.env.example](frontend/.env.example)).

---

## Running Tests

```bash
.venv/bin/pytest -v
```

---

## Load Testing

Simulate 25 concurrent users for 60 seconds against a running FastAPI instance (`uvicorn app.main:app --port 8000`) using [load_tests/locustfile.py](load_tests/locustfile.py) (50% unique cache-miss queries, 30% repeated cache-hit queries, and 20% prompt-injection guardrail probes; exits non-zero if unexpected failures exceed 1%):

```bash
.venv/bin/locust -f load_tests/locustfile.py --headless -u 25 -r 5 -t 60s --stop-timeout 10s --host http://127.0.0.1:8000
```
