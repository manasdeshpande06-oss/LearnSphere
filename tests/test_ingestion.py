"""Pytest unit tests for PDF/YouTube ingestion, tiktoken chunking, and citation metadata."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pymupdf as fitz
import pytest

from app.ingestion.chunker import chunk_segments, count_tokens
from app.ingestion.pdf_parser import parse_pdf
from app.ingestion.schemas import DocumentChunk, RawSegment
from app.ingestion.youtube_parser import extract_video_id, parse_youtube


def test_citation_label_formatting() -> None:
    pdf_chunk = DocumentChunk(
        chunk_id="src1:0",
        source_id="src1",
        source_name="ml_notes.pdf",
        source_type="pdf",
        chunk_index=0,
        text="Gradient descent minimizes the loss.",
        token_count=6,
        page_number=3,
    )
    assert pdf_chunk.citation_label == "[ml_notes.pdf, p. 3]"

    yt_chunk = DocumentChunk(
        chunk_id="src2:0",
        source_id="src2",
        source_name="lecture.yt",
        source_type="youtube",
        chunk_index=0,
        text="Backpropagation computes gradients via chain rule.",
        token_count=7,
        start_sec=255.0,
    )
    assert yt_chunk.citation_label == "[lecture.yt, 04:15]"

    yt_long_chunk = DocumentChunk(
        chunk_id="src2:1",
        source_id="src2",
        source_name="lecture.yt",
        source_type="youtube",
        chunk_index=1,
        text="Long lecture segment.",
        token_count=3,
        start_sec=3665.0,
    )
    assert yt_long_chunk.citation_label == "[lecture.yt, 01:01:05]"


def test_parse_pdf_preserves_page_numbers_and_rejects_empty(tmp_path) -> None:
    pdf_path = tmp_path / "ml_notes.pdf"
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "Page one introduces supervised learning and linear regression.")
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Page two explains regularization with L1 and L2 penalties.")
    doc.save(str(pdf_path))
    doc.close()

    segments = parse_pdf(pdf_path, source_id="pdf_1")
    assert len(segments) == 2
    assert segments[0].page_number == 1
    assert segments[1].page_number == 2
    assert segments[0].source_name == "ml_notes.pdf"

    empty_pdf = tmp_path / "blank.pdf"
    blank_doc = fitz.open()
    blank_doc.new_page()
    blank_doc.save(str(empty_pdf))
    blank_doc.close()

    with pytest.raises(ValueError, match="no extractable text"):
        parse_pdf(empty_pdf)


def test_extract_video_id_and_parse_youtube() -> None:
    assert extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("www.youtube.com/watch/?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("https://youtu.be/dQw4w9WgXcQ?t=42") == "dQw4w9WgXcQ"
    assert extract_video_id("youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("https://www.youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    with pytest.raises(ValueError):
        extract_video_id("https://example.com/not-youtube")

    fake_transcript = [
        SimpleNamespace(text="Welcome to neural networks.", start=12.4),
        SimpleNamespace(text="Let us inspect activation functions.", start=255.0),
    ]
    with patch("app.ingestion.youtube_parser.YouTubeTranscriptApi") as mock_api_cls:
        mock_api_cls.return_value.fetch.return_value = fake_transcript
        segments = parse_youtube("https://youtu.be/dQw4w9WgXcQ", source_id="yt_1")

    assert len(segments) == 2
    assert segments[0].source_type == "youtube"
    assert segments[0].start_sec == 12.4
    assert segments[1].start_sec == 255.0

    # Fallback when direct fetch fails and transcript list has a non-en transcript
    fallback_transcript = SimpleNamespace(
        language_code="hi",
        is_generated=True,
        is_translatable=False,
        fetch=lambda: [SimpleNamespace(text="Namaste students", start=5.0)],
    )
    with patch("app.ingestion.youtube_parser.YouTubeTranscriptApi") as mock_api_cls:
        mock_api_cls.return_value.fetch.side_effect = RuntimeError("No en transcript")
        mock_api_cls.return_value.list.return_value = [fallback_transcript]
        fb_segments = parse_youtube("https://youtu.be/dQw4w9WgXcQ", source_id="yt_2")

    assert len(fb_segments) == 1
    assert fb_segments[0].text == "Namaste students"
    assert fb_segments[0].start_sec == 5.0


def test_tiktoken_chunker_overlap_and_provenance() -> None:
    long_sentence = " ".join(f"token{i}" for i in range(180))
    segments = [
        RawSegment(
            source_id="pdf_test",
            source_name="notes.pdf",
            source_type="pdf",
            text=long_sentence,
            page_number=3,
        )
    ]
    chunks = chunk_segments(segments, chunk_size=80, chunk_overlap=20)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert chunk.token_count <= 80
        assert chunk.page_number == 3
        assert chunk.citation_label == "[notes.pdf, p. 3]"

    # Verify overlap preserves boundary tokens across consecutive chunks
    words_0 = set(chunks[0].text.split())
    words_1 = set(chunks[1].text.split())
    assert len(words_0 & words_1) > 0

    yt_segments = [
        RawSegment(
            source_id="yt_test",
            source_name="lecture.yt",
            source_type="youtube",
            text=f"Sentence number {i} covering transformer self attention.",
            start_sec=float(i * 30),
        )
        for i in range(8)
    ]
    yt_chunks = chunk_segments(yt_segments, chunk_size=35, chunk_overlap=10)
    assert len(yt_chunks) >= 2
    assert all(c.start_sec is not None for c in yt_chunks)
    assert all(c.token_count <= 35 for c in yt_chunks)
    assert count_tokens("hello world") >= 2
