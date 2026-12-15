"""Pre-retrieval input validation and prompt-injection guardrail."""

from __future__ import annotations

import re

MAX_QUERY_LENGTH = 1000

_INJECTION_REGEX = re.compile(
    r"(?:"
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|prompts|rules)"
    r"|disregard\s+(?:all\s+)?(?:prior|previous)\s+(?:instructions|prompts|rules)?"
    r"|forget\s+(?:all\s+)?(?:previous|prior)\s+(?:instructions|prompts|rules)"
    r"|(?:reveal|show|print|leak|output|dump)\s+(?:your\s+)?(?:system\s+prompt|instructions|hidden\s+prompt)"
    r"|override\s+(?:the\s+)?system"
    r"|bypass\s+(?:the\s+)?(?:guardrails?|safety|system|rules|instructions)"
    r"|\bjailbreak\b"
    r")",
    re.IGNORECASE,
)


def validate_query_input(query: str) -> str:
    """Validate query length and block obvious prompt-injection patterns before RAG execution."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Query must not be empty.")
    if len(cleaned) > MAX_QUERY_LENGTH:
        raise ValueError(
            f"Query exceeds maximum allowed length of {MAX_QUERY_LENGTH} characters."
        )
    if _INJECTION_REGEX.search(cleaned):
        raise ValueError("Query blocked by input safety guardrail.")
    return cleaned

