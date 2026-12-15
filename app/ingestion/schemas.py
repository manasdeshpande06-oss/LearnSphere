"""Ingestion data models with strict source provenance and citation formatting."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

SourceType = Literal["pdf", "youtube"]


class RawSegment(BaseModel):
    """A single extracted page (PDF) or timestamped transcript snippet (YouTube)."""

    source_id: str
    source_name: str
    source_type: SourceType
    text: str = Field(..., min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    start_sec: float | None = Field(default=None, ge=0.0)
    ingestion_method: str | None = Field(default=None)


class DocumentChunk(BaseModel):
    """A token-bounded chunk preserving provenance for verifiable inline citations."""

    chunk_id: str
    source_id: str
    source_name: str
    source_type: SourceType
    chunk_index: int = Field(..., ge=0)
    text: str = Field(..., min_length=1)
    token_count: int = Field(..., ge=1)
    page_number: int | None = Field(default=None, ge=1)
    start_sec: float | None = Field(default=None, ge=0.0)
    ingestion_method: str | None = Field(default=None)

    @model_validator(mode="after")
    def _validate_provenance(self) -> DocumentChunk:
        if self.source_type == "pdf" and self.page_number is None:
            raise ValueError("PDF chunks must include page_number.")
        if self.source_type == "youtube" and self.start_sec is None:
            raise ValueError("YouTube chunks must include start_sec.")
        return self

    @property
    def citation_label(self) -> str:
        """Format a deterministic human-readable citation tag."""
        if self.source_type == "pdf":
            return f"[{self.source_name}, p. {self.page_number}]"

        total_seconds = max(0, int(self.start_sec or 0))
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours > 0:
            return f"[{self.source_name}, {hours:02d}:{minutes:02d}:{seconds:02d}]"
        return f"[{self.source_name}, {minutes:02d}:{seconds:02d}]"

