"""Timestamp-aware YouTube transcript extraction using youtube-transcript-api v1.2+."""

from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import YouTubeTranscriptApi

from app.ingestion.schemas import RawSegment

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_WHITESPACE_RE = re.compile(r"\s+")


def extract_video_id(url_or_id: str) -> str:
    """Extract an 11-character YouTube video ID from standard, short, or embed URLs."""
    raw = url_or_id.strip()
    if _VIDEO_ID_RE.match(raw):
        return raw

    if "://" not in raw and ("youtube." in raw.lower() or "youtu.be" in raw.lower()):
        raw = f"https://{raw}"

    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]

    candidate: str | None = None
    if host == "youtu.be":
        candidate = parsed.path.lstrip("/").split("/")[0]
    elif host in {
        "youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtube-nocookie.com",
    }:
        if parsed.path.rstrip("/") == "/watch":
            candidate = parse_qs(parsed.query).get("v", [None])[0]
        else:
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2 and parts[0] in {"shorts", "embed", "live", "v"}:
                candidate = parts[1]

    if candidate and _VIDEO_ID_RE.match(candidate):
        return candidate
    raise ValueError(f"Could not extract a valid YouTube video ID from: {url_or_id!r}")


def _fetch_transcript_with_fallback(
    api: YouTubeTranscriptApi,
    video_id: str,
    languages: Sequence[str],
):
    """Fetch transcript in preferred languages, falling back to en-* or available captions."""
    preferred = list(languages)
    for en_variant in ("en-US", "en-GB", "en-IN", "en-CA", "en-AU"):
        if "en" in preferred and en_variant not in preferred:
            preferred.append(en_variant)

    try:
        return api.fetch(video_id, languages=preferred)
    except Exception as primary_exc:
        try:
            transcript_list = api.list(video_id)
            available = list(transcript_list)
        except Exception:
            raise ValueError(
                f"Failed to fetch YouTube transcript for {video_id}: {primary_exc}"
            ) from primary_exc

        if not available:
            raise ValueError(
                f"No captions/transcripts are available for YouTube video {video_id}."
            ) from primary_exc

        # Prefer any English variant (manual before auto-generated), then translatable, then first available.
        en_matches = [t for t in available if t.language_code.lower().startswith("en")]
        if en_matches:
            en_matches.sort(key=lambda t: bool(getattr(t, "is_generated", False)))
            return en_matches[0].fetch()

        for t in available:
            if getattr(t, "is_translatable", False):
                try:
                    return t.translate("en").fetch()
                except Exception:
                    continue

        return available[0].fetch()


def parse_youtube(
    url_or_id: str,
    source_id: str | None = None,
    source_name: str | None = None,
    languages: Sequence[str] = ("en",),
) -> list[RawSegment]:
    """Fetch timestamped transcript snippets for a YouTube video."""
    video_id = extract_video_id(url_or_id)
    resolved_id = source_id or uuid.uuid4().hex
    resolved_name = source_name or f"{video_id}.yt"

    api = YouTubeTranscriptApi()
    try:
        fetched = _fetch_transcript_with_fallback(api, video_id, languages)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to fetch YouTube transcript for {video_id}: {exc}") from exc

    segments: list[RawSegment] = []
    for snippet in fetched:
        text = _WHITESPACE_RE.sub(" ", getattr(snippet, "text", "") or "").strip()
        if not text:
            continue
        start_sec = max(0.0, float(getattr(snippet, "start", 0.0)))
        segments.append(
            RawSegment(
                source_id=resolved_id,
                source_name=resolved_name,
                source_type="youtube",
                text=text,
                start_sec=start_sec,
            )
        )

    if not segments:
        raise ValueError(f"YouTube transcript for {video_id} is empty.")
    return segments
