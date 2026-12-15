"""Langfuse observability wrapper capturing RAG spans with strict no-op fallback."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class _NoOpSpan:
    """Zero-overhead span object used when Langfuse keys are absent."""

    def update(self, **_kwargs: Any) -> None:
        return None


class RAGTracer:
    """Traces RAG queries and LangGraph node latencies to Langfuse when configured."""

    def __init__(
        self,
        public_key: str | None = None,
        secret_key: str | None = None,
        host: str | None = None,
        settings: Settings | None = None,
    ) -> None:
        cfg = settings or get_settings()
        self._public_key = (
            public_key if public_key is not None else cfg.langfuse_public_key
        ).strip()
        self._secret_key = (
            secret_key if secret_key is not None else cfg.langfuse_secret_key
        ).strip()
        self._host = (host if host is not None else cfg.langfuse_host).strip()
        self._client: Any = None
        self._init_failed = False

    @property
    def is_enabled(self) -> bool:
        """Return True only when both Langfuse keys are configured."""
        return bool(self._public_key and self._secret_key)

    def _get_client(self) -> Any | None:
        if not self.is_enabled or self._init_failed:
            return None
        if self._client is not None:
            return self._client
        try:
            from langfuse import Langfuse

            self._client = Langfuse(
                public_key=self._public_key,
                secret_key=self._secret_key,
                host=self._host or None,
            )
            return self._client
        except Exception as exc:
            logger.warning("Langfuse initialization failed (%s); falling back to no-op.", exc)
            self._init_failed = True
            return None

    @contextmanager
    def trace_query(
        self,
        *,
        user_id: int,
        source_id: str | None,
        query: str,
    ) -> Iterator[Any]:
        """Open a root trace/observation for a RAG query."""
        client = self._get_client()
        if client is None:
            yield _NoOpSpan()
            return

        start = time.perf_counter()
        try:
            cm = client.start_as_current_observation(
                name="rag_query",
                as_type="span",
                input={"query": query},
                metadata={"user_id": user_id, "source_id": source_id},
            )
        except Exception as exc:
            logger.warning("Langfuse trace start failed (%s); continuing without trace.", exc)
            yield _NoOpSpan()
            return

        with cm as root_span:
            try:
                yield root_span
            finally:
                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                try:
                    root_span.update(metadata={"total_latency_ms": elapsed_ms})
                    client.flush()
                except Exception:
                    pass

    @contextmanager
    def span(self, name: str, metadata: dict[str, Any] | None = None) -> Iterator[Any]:
        """Open a child observation capturing node-level latency."""
        client = self._get_client()
        if client is None:
            yield _NoOpSpan()
            return

        start = time.perf_counter()
        try:
            cm = client.start_as_current_observation(
                name=name,
                as_type="span",
                metadata=metadata or {},
            )
        except Exception:
            yield _NoOpSpan()
            return

        with cm as child_span:
            try:
                yield child_span
            finally:
                elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
                try:
                    child_span.update(metadata={"latency_ms": elapsed_ms, **(metadata or {})})
                except Exception:
                    pass

    @staticmethod
    def record_outcome(
        trace_span: Any,
        *,
        refused: bool,
        cache_hit: bool,
        citation_count: int,
    ) -> None:
        """Attach final RAG outcome metadata to the active trace span."""
        if trace_span is None or isinstance(trace_span, _NoOpSpan):
            return
        try:
            trace_span.update(
                output={"refused": refused, "cache_hit": cache_hit, "citation_count": citation_count},
                metadata={"refused": refused, "cache_hit": cache_hit, "citation_count": citation_count},
            )
        except Exception:
            pass

