"""2-Tier YouTube transcript extraction: Tier 1 captions with Tier 2 Gemini video fallback."""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import Sequence
from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import YouTubeTranscriptApi

from app.config import Settings, get_settings
from app.ingestion.schemas import RawSegment

logger = logging.getLogger(__name__)

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_WHITESPACE_RE = re.compile(r"\s+")
_TIMESTAMP_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?\[?(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\]?\s*[-:—–]?\s*(.+)$"
)

YOUTUBE_TRANSCRIPTION_PROMPT = (
    "Watch this YouTube video carefully and produce a detailed, chronological study transcript "
    "covering BOTH spoken narration AND key on-screen visuals (slides, code snippets, diagrams, "
    "formulas, and definitions). Format every section on its own line starting with a timestamp "
    "like `[MM:SS] <detailed notes>` (or `[HH:MM:SS] ...` if over an hour). Preserve exact "
    "technical terms, equations, and concepts shown or spoken."
)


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


def normalize_youtube_url(url_or_id: str) -> tuple[str, str]:
    """Return `(video_id, canonical_watch_url)` for any valid YouTube URL or 11-char ID."""
    video_id = extract_video_id(url_or_id)
    return video_id, f"https://www.youtube.com/watch?v={video_id}"


def _fetch_transcript_with_fallback(
    api: YouTubeTranscriptApi,
    video_id: str,
    languages: Sequence[str],
):
    """Fetch English captions first, then fall back to any available transcript track."""
    preferred = list(languages)
    for en_variant in ("en", "en-US", "en-GB", "en-IN", "en-CA", "en-AU"):
        if en_variant not in preferred:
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

        en_matches = [t for t in available if t.language_code.lower().startswith("en")]
        if en_matches:
            en_matches.sort(key=lambda t: bool(getattr(t, "is_generated", False)))
            return en_matches[0].fetch()

        for track in available:
            if getattr(track, "is_translatable", False):
                try:
                    return track.translate("en").fetch()
                except Exception:
                    continue

        return available[0].fetch()


def parse_timestamped_transcript(
    transcript_text: str,
    source_id: str,
    source_name: str,
    ingestion_method: str = "gemini_video",
) -> list[RawSegment]:
    """Parse `[MM:SS]` / `[HH:MM:SS]` transcript text into timestamped `RawSegment`s."""
    segments: list[RawSegment] = []
    for raw_line in transcript_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _TIMESTAMP_LINE_RE.match(line)
        if match:
            hrs_raw, mins_raw, secs_raw, body = match.groups()
            hours = int(hrs_raw) if hrs_raw is not None else 0
            minutes = int(mins_raw)
            seconds = int(secs_raw)
            start_sec = float(hours * 3600 + minutes * 60 + seconds)
            cleaned = _WHITESPACE_RE.sub(" ", body).strip()
            if cleaned:
                segments.append(
                    RawSegment(
                        source_id=source_id,
                        source_name=source_name,
                        source_type="youtube",
                        text=cleaned,
                        start_sec=start_sec,
                        ingestion_method=ingestion_method,
                    )
                )
        else:
            cleaned = _WHITESPACE_RE.sub(" ", line).strip()
            if not cleaned:
                continue
            if segments:
                segments[-1] = segments[-1].model_copy(
                    update={"text": f"{segments[-1].text} {cleaned}"}
                )
            else:
                segments.append(
                    RawSegment(
                        source_id=source_id,
                        source_name=source_name,
                        source_type="youtube",
                        text=cleaned,
                        start_sec=0.0,
                        ingestion_method=ingestion_method,
                    )
                )
    return segments


def _is_retryable_youtube_gemini_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    text = str(exc).upper()
    if code in {400, 429, 500, 502, 503, 504}:
        return True
    return any(
        marker in text
        for marker in ("INVALID_ARGUMENT", "503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")
    )


def _transcribe_youtube_with_gemini(
    canonical_url: str,
    cfg: Settings,
    *,
    retry_delay_sec: float = 1.5,
) -> str:
    """Invoke Gemini's native YouTube FileData input with a 1-retry transient wrapper."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=cfg.gemini_api_key)
    contents = types.Content(
        parts=[
            types.Part(file_data=types.FileData(file_uri=canonical_url)),
            types.Part(text=YOUTUBE_TRANSCRIPTION_PROMPT),
        ]
    )

    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            response = client.models.generate_content(
                model=cfg.llm_model,
                contents=contents,
            )
            text = (getattr(response, "text", None) or "").strip()
            if not text:
                raise ValueError("Gemini returned an empty transcript for this video.")
            return text
        except Exception as exc:
            last_exc = exc
            if attempt == 0 and _is_retryable_youtube_gemini_error(exc):
                logger.warning(
                    "Gemini YouTube fallback transient error for %s (%s); retrying once.",
                    canonical_url,
                    exc,
                )
                if retry_delay_sec > 0:
                    time.sleep(retry_delay_sec)
                continue
            raise
    assert last_exc is not None
    raise last_exc


def parse_youtube(
    url_or_id: str,
    source_id: str | None = None,
    source_name: str | None = None,
    languages: Sequence[str] = ("en", "en-US", "en-GB"),
    settings: Settings | None = None,
    retry_delay_sec: float = 1.5,
) -> list[RawSegment]:
    """Fetch timestamped YouTube segments via Tier 1 captions or Tier 2 Gemini video fallback."""
    video_id, canonical_url = normalize_youtube_url(url_or_id)
    resolved_id = source_id or uuid.uuid4().hex
    resolved_name = source_name or f"{video_id}.yt"

    tier1_error: str | None = None
    api = YouTubeTranscriptApi()
    try:
        fetched = _fetch_transcript_with_fallback(api, video_id, languages)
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
                    ingestion_method="captions",
                )
            )
        if segments:
            logger.info(
                "YouTube ingestion for %s succeeded via Tier 1 (captions): %d segments.",
                canonical_url,
                len(segments),
            )
            return segments
        tier1_error = f"YouTube transcript for {video_id} is empty."
    except Exception as exc:
        tier1_error = str(exc)
        logger.info(
            "YouTube Tier 1 captions unavailable for %s (%s); evaluating Tier 2 Gemini fallback.",
            canonical_url,
            tier1_error,
        )

    cfg = settings or get_settings()
    if not cfg.gemini_api_key:
        raise ValueError(
            f"Unable to extract captions for YouTube video {video_id} ({tier1_error}), and "
            "GEMINI_API_KEY is not configured for video fallback. Ensure the video is public "
            "with captions enabled or configure GEMINI_API_KEY."
        )

    try:
        transcript_text = _transcribe_youtube_with_gemini(
            canonical_url,
            cfg,
            retry_delay_sec=retry_delay_sec,
        )
        segments = parse_timestamped_transcript(
            transcript_text,
            source_id=resolved_id,
            source_name=resolved_name,
            ingestion_method="gemini_video",
        )
        if not segments:
            raise ValueError("Gemini video transcript contained no usable content.")
        logger.info(
            "YouTube ingestion for %s succeeded via Tier 2 (gemini_video): %d segments.",
            canonical_url,
            len(segments),
        )
        return segments
    except Exception as tier2_exc:
        logger.warning(
            "YouTube Tier 2 Gemini fallback failed for %s: %s",
            canonical_url,
            tier2_exc,
        )
        raise ValueError(
            f"Could not ingest YouTube video {video_id}. Captions were unavailable ({tier1_error}) "
            f"and Gemini video understanding failed ({tier2_exc}). Please verify the video is public, "
            "non-age-restricted, or has captions enabled."
        ) from tier2_exc
