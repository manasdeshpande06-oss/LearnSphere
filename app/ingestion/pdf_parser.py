"""Page-aware PDF text extraction using PyMuPDF (fitz)."""

from __future__ import annotations

import re
import uuid
from pathlib import Path

import pymupdf as fitz

from app.ingestion.schemas import RawSegment

_WHITESPACE_RE = re.compile(r"\s+")


def parse_pdf(
    file_path: str | Path,
    source_id: str | None = None,
    source_name: str | None = None,
    max_pages: int | None = None,
) -> list[RawSegment]:
    """Extract non-empty, whitespace-normalized page segments from a PDF file."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    resolved_id = source_id or uuid.uuid4().hex
    resolved_name = source_name or path.name
    segments: list[RawSegment] = []

    try:
        with fitz.open(str(path)) as doc:
            if max_pages is not None and len(doc) > max_pages:
                raise ValueError(
                    f"PDF has {len(doc)} pages, exceeding the limit of {max_pages} pages."
                )
            for idx, page in enumerate(doc, start=1):
                raw_text = page.get_text("text") or ""
                cleaned = _WHITESPACE_RE.sub(" ", raw_text).strip()
                if not cleaned:
                    continue
                segments.append(
                    RawSegment(
                        source_id=resolved_id,
                        source_name=resolved_name,
                        source_type="pdf",
                        text=cleaned,
                        page_number=idx,
                    )
                )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Invalid or corrupt PDF file: {exc}") from exc

    if not segments:
        raise ValueError("PDF contains no extractable text.")
    return segments
