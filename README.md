# LearnSphere

### AI-Powered Study & Active Recall Platform | Grounded RAG for PDFs and YouTube Lectures

**LearnSphere** is an AI-powered learning assistant that transforms dense PDFs and YouTube lectures into citation-backed Q&A, structured study guides, and active-recall flashcards.

The platform integrates **Large Language Models (LLMs), Retrieval-Augmented Generation (RAG), semantic vector search, Server-Sent Events (SSE), and PostgreSQL with `pgvector`** into a unified study workspace.

Users can upload PDFs, ingest YouTube lecture URLs, switch cleanly between multiple study materials, ask grounded questions with inline citations, and generate flashcards without leaving a single interface.

**Live Application:** https://learnsphereai-app.vercel.app

**Backend API:** https://learnsphere-q086.onrender.com

**Readiness Probe:** https://learnsphere-q086.onrender.com/health/ready

**Repository:** https://github.com/manasdeshpande06-oss/learnsphere

---

## 1. Project Overview

Studying from long technical PDFs and multi-hour YouTube lectures often requires manually skimming pages, scrubbing through video timestamps, and building flashcards from scratch.

LearnSphere streamlines this workflow through a source-isolated, grounded RAG pipeline.

Users upload their study materials once, and the platform parses, chunks, embeds, and persists them in PostgreSQL (`pgvector`). Every downstream interaction—streaming chat, summaries, study guides, key concepts, and active recall—is strictly scoped to the selected source so answers stay grounded and verifiable.

The platform supports three primary learning workflows:

- **Grounded Q&A:** Answers questions in real time over SSE with inline source citations (including YouTube timestamps) and explicit refusal on out-of-scope queries.
- **Structured Learning Tools:** Generates summaries, study guides, and key concepts from representative chunks of the active PDF or lecture.
- **Active Recall:** Creates source-specific flashcard and quiz decks with interactive grading.

LearnSphere is engineered to run reliably under strict free-tier production constraints (**512 MB RAM / 0.1 CPU** on Render) with persistent vector storage and automated end-to-end test coverage.

## 2. Key Features

### 2.1 Multi-Source Ingestion (PDF & YouTube)

Supports ingesting both written documents and video lectures into a unified vector store.

- Upload PDFs with built-in resource guards (**25 MB file size limit** and **150-page limit**) to prevent memory exhaustion.
- Ingest YouTube lecture URLs (including standard links, `/shorts/`, and 11-character video IDs) with timestamped transcript extraction.
- Split extracted text into overlapping semantic chunks with page and timestamp metadata.
- Generate batched embeddings via the Google Gemini Embeddings API (`EMBEDDING_PROVIDER=gemini`) to keep container memory low in production.
- Persist document metadata and embeddings in PostgreSQL + `pgvector` so study materials survive server restarts and redeploys.

### 2.2 Grounded Streaming Q&A

Enables real-time conversational study over the selected material.

- Streams responses token-by-token over Server-Sent Events (`POST /api/query/stream`).
- Retrieves relevant chunks using PostgreSQL `pgvector` cosine distance (`<=>`).
- Attaches inline source citations, including video timestamps (e.g., `[attention_lecture.yt, 01:15]`).
- Enforces explicit refusal when a user asks an out-of-scope question not supported by the retrieved context.

### 2.3 Active Recall & Learning Tools

Turns passive reading and watching into active study sessions.

- One-click **Summary**, **Study Guide**, and **Key Concepts** generation (`POST /api/query`).
- Source-scoped **Active Recall** flashcard and quiz generation (`POST /api/recall/generate`).
- Interactive recall grading and deck selection synced with the active workspace source.

### 2.4 Strict Source & User Isolation

Prevents cross-document and cross-user context leakage.

- Every retrieval, summary, and flashcard query is filtered by both `user_id` and `source_id` in `PgVectorStore`.
- Switching between multiple PDFs and YouTube videos in the sidebar updates a single normalized `activeSource` state across chat, learning tools, and Active Recall.
- Workspace hydration (`GET /api/documents` / `/api/sources`) reconciles frontend state with the backend and prunes stale `localStorage` entries.

### 2.5 Production Hardening & Reliability

Designed for stability on resource-constrained cloud infrastructure.

- Readiness health probe (`GET /health/ready`) validating PostgreSQL connectivity, `pgvector` availability, and live RSS memory usage.
- Automatic `http://` to `https://` API URL normalization in the frontend to prevent TLS redirects from downgrading `POST` requests into `405 Method Not Allowed`.
- Un-dimensioned `VECTOR` schema with `embedding_dim` filtering and SQLite `JsonVector` fallback for fast offline tests.

## 3. System Architecture

LearnSphere follows a modular architecture separating the React frontend, FastAPI orchestration layer, ingestion pipeline, `pgvector` storage, and Gemini LLM services.

### High-Level Architecture

```mermaid
flowchart TD
    A[User] --> B[React + Vite Frontend]
    B -->|HTTPS / SSE| C[FastAPI Backend]

    C -->|Upload PDF / YouTube URL| D[Ingestion & Resource Guards]
    D --> E[PDF & YouTube Parsers]
    E --> F[Gemini Embeddings API]
    F --> G[(PostgreSQL + pgvector)]

    C -->|Chat / Summary / Recall| H[PgVectorStore Retrieval]
    H -->|Cosine Distance <=><br/>Scoped by user_id + source_id| G
    G --> I[Grounded Prompt & Refusal Guard]
    I --> J[Gemini Generation API]
    J -->|SSE Stream / JSON| B
```

### Component Responsibilities

| Component | Responsibility |
| --- | --- |
| React + Vite Frontend | Study dashboard, source sidebar, SSE streaming chat, learning tools, and Active Recall UI |
| FastAPI Backend | REST & SSE endpoints, request validation, auth, and workflow orchestration |
| Ingestion & Resource Guards | Enforces 25 MB / 150-page limits before parsing uploaded files |
| PDF & YouTube Parsers | Extracts page-aware PDF text and timestamped YouTube lecture transcripts |
| Gemini Embeddings API | Generates batched semantic embeddings without loading heavy local models into RAM |
| PostgreSQL + `pgvector` | Stores `documents` metadata and `document_chunks` vectors with `<=>` cosine search |
| `PgVectorStore` | Handles vector upserts, `user_id` + `source_id` scoped retrieval, representative chunks, and cleanup |
| Grounded Prompt & Refusal Guard | Injects citation requirements and enforces refusal on unsupported out-of-scope queries |
| Active Recall Service | Generates structured flashcard/quiz decks and grades user responses |
| Readiness Probe (`/health/ready`) | Reports database, `pgvector`, and container memory readiness |

### End-to-End Request Lifecycle

1. The user uploads a PDF or submits a YouTube URL through the React dashboard.
2. FastAPI validates file size (≤ 25 MB) and page count (≤ 150 pages), parses the content, and splits it into chunks with page or timestamp metadata.
3. The ingestion pipeline generates batched embeddings via the Gemini API and upserts the vectors into PostgreSQL (`document_chunks`).
4. The frontend normalizes the returned source into `activeSource` and keeps the sidebar, chat panel, and Active Recall deck synchronized.
5. When the user asks a question, the frontend sends `{ query, source_id }` to `POST /api/query/stream`.
6. `PgVectorStore` executes a cosine distance search (`<=>`) strictly filtered by `user_id` and `source_id`.
7. Retrieved chunks are passed to Gemini with grounding, citation, and refusal instructions, and tokens stream back to the UI over SSE.
8. When the user triggers Summaries, Study Guides, or Active Recall, the backend fetches representative chunks for the active `source_id` and returns structured study outputs or flashcards.

## 4. Technology Stack

| Layer | Technologies |
| --- | --- |
| Frontend | React, Vite, JavaScript, Server-Sent Events (SSE) |
| Backend | Python 3.12, FastAPI, SQLAlchemy, Pydantic |
| Database & Vector Store | PostgreSQL, `pgvector` (`<=>` cosine distance), SQLite (`JsonVector` test fallback) |
| LLM & Embeddings | Google Gemini API (Generation + Batched Embeddings), optional local FastEmbed (dev) |
| Ingestion | PDF text extraction, YouTube transcript parsing |
| Testing & Evaluation | `pytest` (67 automated tests), DeepEval quality gates |
| Deployment | Vercel (Frontend), Render (Backend), Managed PostgreSQL (Neon / Supabase) |
| Version Control | Git, GitHub |

## 5. Example Use Cases

### PDF Study & Grounded Q&A

- Upload a 40-page machine learning paper or textbook chapter.
- Ask targeted conceptual questions and receive citation-backed explanations.
- Generate a structured study guide and key concepts list for exam revision.

### YouTube Lecture Analysis

- Paste a YouTube lecture URL into the workspace.
- Ask about specific topics covered in the lecture and jump directly to cited timestamps (e.g., `[attention_lecture.yt, 01:15]`).
- Generate a concise summary of the lecture without re-watching the full video.

### Multi-Source Switching & Active Recall

- Upload multiple PDFs and YouTube lectures into the same workspace.
- Switch between sources in the sidebar with zero cross-document leakage.
- Generate Active Recall flashcards scoped strictly to the currently selected source.

### Out-of-Scope Refusal

- Ask an unrelated question (e.g., *"What is the recipe for chocolate cake?"*) while a technical PDF is selected.
- Verify that the system explicitly refuses rather than hallucinating from general knowledge.

## 6. Database and Vector Management

LearnSphere uses PostgreSQL with the `pgvector` extension as both its relational database and persistent vector store.

### Schema Design

- **`documents`:** Stores user-owned source metadata (`source_id`, `user_id`, title, source type, URI, chunk count).
- **`document_chunks`:** Stores text chunks alongside `user_id`, `source_id`, `metadata` (JSON), `embedding_dim`, and `embedding` (`pgvector.sqlalchemy.Vector()`).

### Flexible Embedding Support

The `embedding` column uses an un-dimensioned `VECTOR` type paired with `embedding_dim` filtering (and a SQLite `JsonVector` variant for local tests). This allows:

- **Production:** 3072-dim Gemini embeddings with low container RAM usage.
- **Local Development:** 384-dim local FastEmbed embeddings when developing offline.
- **Automated Testing:** Deterministic SQLite + `JsonVector` cosine similarity fallback without requiring a live PostgreSQL daemon.

## 7. Project Structure

```text
learnsphere/
│
├── app/
│   ├── api/
│   │   ├── auth.py
│   │   ├── ingest.py
│   │   ├── query.py
│   │   └── recall.py
│   ├── ingestion/
│   ├── rag/
│   │   ├── hybrid_search.py
│   │   ├── recall_generator.py
│   │   └── vector_store.py
│   ├── config.py
│   ├── dependencies.py
│   ├── main.py
│   └── models.py
│
├── frontend/
│   └── src/
│       └── Chatpdf/
│           ├── ActiveRecallPage.jsx
│           ├── ChatpdfDashboard.jsx
│           ├── RightPanel.jsx
│           ├── Sidebar.jsx
│           ├── SourceViewer.jsx
│           └── api.js
│
├── evals/
│   └── last_eval_report.json
│
├── tests/
│   ├── test_e2e_source_switching.py
│   ├── test_eval_gates.py
│   ├── test_pgvector_store.py
│   ├── test_phase2_hardening.py
│   └── test_embedder.py
│
├── screenshots/
├── docker-compose.yml
├── pyproject.toml
├── render.yaml
├── requirements.txt
└── README.md
```

## 8. Local Development Setup

### Prerequisites

- Python 3.12
- Node.js and npm
- Google Gemini API key (`GEMINI_API_KEY`)
- PostgreSQL with `pgvector` (e.g., Neon or Supabase) — or omit for local SQLite development

### Clone the Repository

```bash
git clone [https://github.com/manasdeshpande06-oss/learnsphere.git](https://github.com/manasdeshpande06-oss/learnsphere.git)

cd learnsphere
```

### Set Up the Python Environment

```bash
python3.12 -m venv .venv

source .venv/bin/activate

pip install -r requirements.txt
```

### Configure Environment Variables

Copy `.env.example` to `.env` and configure:

- `GEMINI_API_KEY` — Google Gemini API key for embeddings and generation.
- `EMBEDDING_PROVIDER` — Set to `gemini` (recommended for low RAM) or `local`.
- `DATABASE_URL` — PostgreSQL connection string (with `pgvector` enabled) or local SQLite path.

Never commit `.env` files, API keys, or database credentials.

### Start the Backend

From the project root:

```bash
uvicorn app.main:app --reload
```

Backend: `http://127.0.0.1:8000`

API documentation: `http://127.0.0.1:8000/docs`

### Start the Frontend

Open a second terminal:

```bash
cd frontend

npm install

npm run dev
```

Frontend: `http://localhost:5173`

## 9. Testing and Evaluation

LearnSphere includes both an automated software test suite and a RAG evaluation harness.

### Automated Software Testing (`67 passed`)

Run the full test suite using:

```bash
.venv/bin/pytest -v
```

Coverage includes:

- **End-to-End Source Switching (`tests/test_e2e_source_switching.py`):** Fresh PDF upload, multi-PDF switching (`A -> B -> A`) with zero chunk leakage, mixed YouTube + PDF switching with timestamped citations, out-of-scope refusal, workspace reload persistence, invalid `source_id` handling, and `user_id` isolation.
- **PostgreSQL + `pgvector` (`tests/test_pgvector_store.py`):** `CREATE EXTENSION IF NOT EXISTS vector`, `<=>` cosine distance SQL compilation, CRUD operations, and `/api/sources` + `/api/documents` hydration.
- **Production Hardening (`tests/test_phase2_hardening.py`):** File-size/page-limit guards and `/health/ready` checks.

### RAG Evaluation Infrastructure (`tests/test_eval_gates.py`)

Offline deterministic evaluation suite (`n = 30`):

| Metric | Score | Objective |
| --- | --- | --- |
| **Recall@5** | **100.00%** | Ground-truth chunk retrieved within top 5 results |
| **MRR@5** | **0.89** | Ranking precision of the first relevant chunk |
| **Faithfulness** | **93.33%** | Generated claims supported by retrieved context |
| **Citation Accuracy** | **93.33%** | Inline citations match retrieved source chunks |
| **Refusal Accuracy** | **66.67%** | Out-of-scope queries explicitly refused |
| **P95 Latency (offline)** | **4.2 ms** | Offline pipeline execution latency |

Live DeepEval quality gates are also included and can be executed with:

```bash
RUN_LIVE_EVALS=1 .venv/bin/pytest tests/test_eval_gates.py -v -s
```

## 10. Deployment Architecture

LearnSphere uses a split cloud deployment architecture optimized for $0/month free-tier hosting.

### Frontend

- **Framework:** React + Vite
- **Hosting:** Vercel
- **Root Directory:** `frontend/`
- **Application:** https://learnsphereai-app.vercel.app

### Backend

- **Framework:** FastAPI
- **Hosting:** Render (Free Tier — 512 MB RAM / 0.1 CPU)
- **Application:** https://learnsphere-q086.onrender.com
- **Readiness Probe:** https://learnsphere-q086.onrender.com/health/ready

### Database & Vector Storage

- **Database:** PostgreSQL + `pgvector` (Neon / Supabase)
- **Persistence:** Embeddings and document metadata persist across Render restarts and redeploys.

### Deployment Overview

```mermaid
flowchart TD
    USER[User Browser]

    subgraph VERCEL["Vercel - Frontend"]
        REACT[React + Vite Application]
        URL[HTTPS Auto-Upgrade Client]
        REACT --> URL
    end

    subgraph RENDER["Render - Backend (512MB RAM)"]
        FASTAPI[FastAPI Application]
        INGEST[PDF / YouTube Ingestion]
        RAG[PgVectorStore & Recall Engine]
        FASTAPI --> INGEST
        FASTAPI --> RAG
    end

    subgraph EXTERNAL["External Services"]
        PG[(PostgreSQL + pgvector)]
        GEMINI[Google Gemini API<br/>Embeddings + Generation]
    end

    USER --> REACT
    URL -->|HTTPS / SSE| FASTAPI

    INGEST --> GEMINI
    INGEST --> PG
    RAG --> PG
    RAG --> GEMINI
```

## 11. Engineering Challenges and Technical Decisions

**Migrating from Ephemeral Qdrant to PostgreSQL + `pgvector`**

Local Qdrant storage on Render's ephemeral filesystem wiped vector indices on every deploy or 15-minute idle spin-down, leaving orphaned document records with zero chunks. Replacing Qdrant with `pgvector` inside PostgreSQL provided persistent vector storage at $0 cost and simplified `user_id` + `source_id` isolation.

**Operating Within a 512 MB RAM / 0.1 CPU Budget**

Running local ONNX embeddings (`EMBEDDING_PROVIDER=local`) alongside PDF parsing pushed container memory past Render's 512 MB ceiling, causing OOM crashes (`502` / missing CORS headers). Offloading production embeddings to the Gemini API and enforcing 25 MB / 150-page upload guards kept memory usage stable.

**Preventing TLS Redirect `405 Method Not Allowed` Errors**

Hardened frontend API base URL resolution to automatically upgrade non-localhost `http://` URLs to `https://`, preventing Render's TLS redirect from downgrading `POST /api/recall/generate` requests into `GET`.

**Unified Frontend Source State**

Normalized `activeSource` across fresh uploads, `/api/documents` hydration, and sidebar clicks so chat, summaries, and Active Recall stay synchronized across source switches and page reloads.

## 12. Current Limitations and Future Improvements

Potential areas for continued development include:

- Tightening the out-of-scope refusal threshold to push Refusal Accuracy above 90%.
- Adding spaced-repetition scheduling (SM-2) to Active Recall flashcard decks.
- Expanding live DeepEval faithfulness and relevancy checks into automated CI release gates.
- Supporting additional study formats such as PowerPoint slides and audio lecture recordings.
- Reducing cold-start latency on free-tier backend wake-ups.

These are areas for future development, not features claimed as already completed.

## 13. About

**Manas Deshpande**

Computer Engineering Student | AI & Machine Learning

Interested in developing practical AI applications involving Large Language Models, Retrieval-Augmented Generation, evaluation pipelines, and production-ready backend systems.

**GitHub:** https://github.com/manasdeshpande06-oss

**Live Project:** https://learnsphereai-app.vercel.app

---

*LearnSphere — Grounded RAG & Active Recall for PDFs and YouTube Lectures.*
