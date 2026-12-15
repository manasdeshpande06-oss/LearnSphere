"""Token-aware chunking with overlap using tiktoken (cl100k_base)."""

from __future__ import annotations

from functools import lru_cache

import tiktoken

from app.ingestion.schemas import DocumentChunk, RawSegment


@lru_cache(maxsize=1)
def _get_encoding() -> tiktoken.Encoding:
    """Lazily load and cache the `cl100k_base` tiktoken encoder."""
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count BPE tokens using `cl100k_base`."""
    return len(_get_encoding().encode(text))


def _slice_token_windows(
    tokens: list[int],
    chunk_size: int,
    chunk_overlap: int,
) -> list[list[int]]:
    """Split a token list into overlapping windows of at most `chunk_size` tokens."""
    if len(tokens) <= chunk_size:
        return [tokens]

    windows: list[list[int]] = []
    step = chunk_size - chunk_overlap
    start = 0
    while start < len(tokens):
        window = tokens[start : start + chunk_size]
        if not window:
            break
        windows.append(window)
        if start + chunk_size >= len(tokens):
            break
        start += step
    return windows


def _chunk_pdf_segments(
    segments: list[RawSegment],
    chunk_size: int,
    chunk_overlap: int,
    start_index: int,
) -> list[DocumentChunk]:
    """Chunk PDF segments page-by-page so each chunk preserves its exact page_number."""
    encoding = _get_encoding()
    chunks: list[DocumentChunk] = []
    idx = start_index
    for seg in segments:
        tokens = encoding.encode(seg.text)
        for window in _slice_token_windows(tokens, chunk_size, chunk_overlap):
            text = encoding.decode(window).strip()
            if not text:
                continue
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{seg.source_id}:{idx}",
                    source_id=seg.source_id,
                    source_name=seg.source_name,
                    source_type="pdf",
                    chunk_index=idx,
                    text=text,
                    token_count=len(window),
                    page_number=seg.page_number,
                    ingestion_method=seg.ingestion_method,
                )
            )
            idx += 1
    return chunks


def _chunk_youtube_segments(
    segments: list[RawSegment],
    chunk_size: int,
    chunk_overlap: int,
    start_index: int,
) -> list[DocumentChunk]:
    """Merge short YouTube snippets into token-bounded chunks preserving earliest start_sec."""
    encoding = _get_encoding()
    chunks: list[DocumentChunk] = []
    idx = start_index
    buffer_items: list[tuple[RawSegment, list[int]]] = []
    buffer_tokens = 0

    def _flush_buffer() -> None:
        nonlocal idx, buffer_items, buffer_tokens
        if not buffer_items:
            return
        combined_tokens = [tok for _, toks in buffer_items for tok in toks]
        first_seg = buffer_items[0][0]
        text = encoding.decode(combined_tokens).strip()
        if text:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{first_seg.source_id}:{idx}",
                    source_id=first_seg.source_id,
                    source_name=first_seg.source_name,
                    source_type="youtube",
                    chunk_index=idx,
                    text=text,
                    token_count=len(combined_tokens),
                    start_sec=first_seg.start_sec,
                    ingestion_method=first_seg.ingestion_method,
                )
            )
            idx += 1

        # Retain trailing snippets up to `chunk_overlap` tokens for context continuity.
        if chunk_overlap <= 0:
            buffer_items = []
            buffer_tokens = 0
            return

        retained: list[tuple[RawSegment, list[int]]] = []
        retained_count = 0
        for item in reversed(buffer_items):
            item_len = len(item[1])
            if retained_count + item_len > chunk_overlap:
                break
            retained.insert(0, item)
            retained_count += item_len
        buffer_items = retained
        buffer_tokens = retained_count

    for seg in segments:
        seg_tokens = encoding.encode(seg.text)
        if not seg_tokens:
            continue

        # If a single snippet exceeds chunk_size, flush existing buffer and window-split it.
        if len(seg_tokens) > chunk_size:
            _flush_buffer()
            buffer_items = []
            buffer_tokens = 0
            for window in _slice_token_windows(seg_tokens, chunk_size, chunk_overlap):
                text = encoding.decode(window).strip()
                if not text:
                    continue
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{seg.source_id}:{idx}",
                        source_id=seg.source_id,
                        source_name=seg.source_name,
                        source_type="youtube",
                        chunk_index=idx,
                        text=text,
                        token_count=len(window),
                        start_sec=seg.start_sec,
                        ingestion_method=seg.ingestion_method,
                    )
                )
                idx += 1
            continue

        if buffer_tokens + len(seg_tokens) > chunk_size and buffer_items:
            _flush_buffer()

        # Add a separating space token if buffer already has content so words don't glue together.
        spaced_text = f" {seg.text}" if buffer_items else seg.text
        spaced_tokens = encoding.encode(spaced_text)
        if buffer_tokens + len(spaced_tokens) > chunk_size and buffer_items:
            _flush_buffer()
            spaced_text = f" {seg.text}" if buffer_items else seg.text
            spaced_tokens = encoding.encode(spaced_text)
            if buffer_tokens + len(spaced_tokens) > chunk_size:
                buffer_items = []
                buffer_tokens = 0
                spaced_tokens = seg_tokens

        buffer_items.append((seg, spaced_tokens))
        buffer_tokens += len(spaced_tokens)

    if buffer_items:
        _flush_buffer()

    return chunks


def chunk_segments(
    segments: list[RawSegment],
    chunk_size: int = 400,
    chunk_overlap: int = 60,
) -> list[DocumentChunk]:
    """Convert extracted `RawSegment` items into overlapping `DocumentChunk` records."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")
    if not segments:
        return []

    chunks: list[DocumentChunk] = []
    # Group contiguous runs by source_type so mixed lists also remain cleanly chunked.
    run: list[RawSegment] = [segments[0]]
    for seg in segments[1:]:
        if seg.source_type == run[0].source_type and seg.source_id == run[0].source_id:
            run.append(seg)
        else:
            if run[0].source_type == "pdf":
                chunks.extend(_chunk_pdf_segments(run, chunk_size, chunk_overlap, len(chunks)))
            else:
                chunks.extend(_chunk_youtube_segments(run, chunk_size, chunk_overlap, len(chunks)))
            run = [seg]

    if run[0].source_type == "pdf":
        chunks.extend(_chunk_pdf_segments(run, chunk_size, chunk_overlap, len(chunks)))
    else:
        chunks.extend(_chunk_youtube_segments(run, chunk_size, chunk_overlap, len(chunks)))

    return chunks
