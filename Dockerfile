# syntax=docker/dockerfile:1

FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.lock ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.lock


FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    FASTEMBED_CACHE_PATH=/app/model_cache/fastembed \
    FLASHRANK_CACHE_DIR=/app/model_cache/flashrank \
    TIKTOKEN_CACHE_DIR=/app/model_cache/tiktoken

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    && rm -rf /var/lib/apt/lists/* \
    && addgroup --system app \
    && adduser --system --ingroup app app

COPY --from=builder /opt/venv /opt/venv

# Bake FastEmbed, FlashRank, and tiktoken caches into the image (fail loudly if any download fails)
RUN mkdir -p /app/model_cache/fastembed /app/model_cache/flashrank /app/model_cache/tiktoken \
    && python -c "import os; \
from fastembed import TextEmbedding; \
from flashrank import Ranker; \
import tiktoken; \
list(TextEmbedding(model_name='BAAI/bge-small-en-v1.5', cache_dir=os.environ['FASTEMBED_CACHE_PATH']).embed(['warmup'])); \
Ranker(model_name='ms-marco-MiniLM-L-12-v2', cache_dir=os.environ['FLASHRANK_CACHE_DIR']); \
tiktoken.get_encoding('cl100k_base').encode('warmup')" \
    && chown -R app:app /app

COPY --chown=app:app pyproject.toml README.md ./
COPY --chown=app:app app ./app
COPY --chown=app:app evals ./evals

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3)" || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
