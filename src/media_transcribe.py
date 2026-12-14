"""Audio and video transcription pipeline with timestamps and interactive player synchronization.

Supports audio files (WAV, MP3, M4A, AAC, OGG, FLAC) and video files (MP4, AVI, MOV, WEBM, MKV).
Transcribes speech into timestamped segments and generates structured DocLang XML for viewing and export.
"""

from __future__ import annotations

import html
import io
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import av
import numpy as np

AUDIO_SUFFIXES: frozenset[str] = frozenset({".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac"})
VIDEO_SUFFIXES: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".webm", ".mkv"})
MEDIA_SUFFIXES: frozenset[str] = AUDIO_SUFFIXES | VIDEO_SUFFIXES

_cached_whisper_models: dict[str, Any] = {}


def is_audio(path: str | Path) -> bool:
    """Return True if path points to a supported audio format."""
    return Path(path).suffix.lower() in AUDIO_SUFFIXES


def is_video(path: str | Path) -> bool:
    """Return True if path points to a supported video format."""
    return Path(path).suffix.lower() in VIDEO_SUFFIXES


def is_media(path: str | Path) -> bool:
    """Return True if path is an audio or video file."""
    return Path(path).suffix.lower() in MEDIA_SUFFIXES


def format_timestamp(seconds: float) -> str:
    """Format seconds into HH:MM:SS or MM:SS timestamp string."""
    if seconds < 0:
        seconds = 0.0
    total_seconds = int(seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def segments_to_doclang(segments: list[dict[str, Any]], title: str = "") -> str:
    """Convert timestamped transcript segments into structured DocLang XML."""
    lines = ["<doclang>"]
    if title:
        lines.append(f"<page_header>Transcript: {html.escape(title)}</page_header>")
    for seg in segments:
        start_fmt = seg.get("start_formatted", format_timestamp(seg.get("start", 0.0)))
        end_fmt = seg.get("end_formatted", format_timestamp(seg.get("end", 0.0)))
        text = html.escape(seg.get("text", "").strip())
        lines.append(f"<text>[{start_fmt} - {end_fmt}] {text}</text>")
    lines.append("</doclang>")
    return "".join(lines)


def render_media_viewer_html(
    media_url: str,
    is_video_file: bool,
    segments: list[dict[str, Any]],
    complete: bool = False,
    media_filename: str = "",
) -> str:
    """Render the synchronized Carbon Media Player and Transcript side-by-side view."""
    filename_display = html.escape(media_filename or "Media File")
    media_url_escaped = html.escape(media_url, quote=True)

    if is_video_file:
        player_html = (
            f'<div class="vw-media-player-container">'
            f'<video id="vw-active-media" class="vw-video-element" controls playsinline preload="metadata" '
            f'src="{media_url_escaped}"></video>'
            f"</div>"
        )
    else:
        player_html = (
            f'<div class="vw-media-player-container vw-audio-container">'
            f'<div class="vw-audio-badge"><span class="cds--tag cds--tag--purple">Audio Track</span></div>'
            f'<audio id="vw-active-media" class="vw-audio-element" controls preload="metadata" '
            f'src="{media_url_escaped}"></audio>'
            f"</div>"
        )

    # Transcript segments list
    seg_items = []
    for idx, seg in enumerate(segments):
        start = seg.get("start", 0.0)
        end = seg.get("end", 0.0)
        start_fmt = seg.get("start_formatted", format_timestamp(start))
        end_fmt = seg.get("end_formatted", format_timestamp(end))
        text = html.escape(seg.get("text", "").strip())
        seg_items.append(
            f'<div class="vw-transcript-segment" id="vw-seg-{idx}" data-idx="{idx}" '
            f'data-start="{start:.3f}" data-end="{end:.3f}" onclick="window.__vwSeekMedia({start})">'
            f'<div class="vw-segment-header">'
            f'<span class="vw-segment-time cds--tag cds--tag--blue cds--tag--sm">{start_fmt} - {end_fmt}</span>'
            f"</div>"
            f'<p class="vw-segment-text">{text}</p>'
            f"</div>"
        )

    transcript_content = "".join(seg_items) if seg_items else (
        '<div class="vw-transcript-empty">'
        '<div class="vw-empty-spinner"></div>'
        '<p class="cds--type-body-short-01">Transcribing media with timestamps…</p>'
        "</div>"
    )

    status_tag = (
        '<span class="cds--tag cds--tag--green cds--tag--sm">Complete</span>'
        if complete
        else '<span class="cds--tag cds--tag--warm-gray cds--tag--sm">Transcribing…</span>'
    )

    return f"""
<div class="vw-media-sync-view">
  <div class="vw-media-left-pane">
    <div class="vw-media-pane-header">
      <span class="vw-media-pane-title cds--type-heading-01">{filename_display}</span>
      <span class="cds--tag cds--tag--teal cds--tag--sm">{"Video" if is_video_file else "Audio"}</span>
    </div>
    <div class="vw-media-player-wrapper">
      {player_html}
    </div>
    <div class="vw-media-pane-footer">
      <span class="cds--type-label-01">Click any timestamp in the preview to jump playback directly to that moment.</span>
    </div>
  </div>
  <div class="vw-transcript-right-pane">
    <div class="vw-transcript-header">
      <div class="vw-transcript-title-row">
        <span class="cds--type-heading-01">Transcript Preview</span>
        {status_tag}
      </div>
      <span class="cds--type-helper-text-01">Synchronized playback transcript with timestamps</span>
    </div>
    <div id="vw-transcript-scroll" class="vw-transcript-scroll-area">
      {transcript_content}
    </div>
  </div>
</div>
"""


def decode_media_audio(input_file: str | Path, sampling_rate: int = 16000) -> np.ndarray:
    """Decode audio track from an audio or video file into a 16kHz mono float32 numpy array."""
    resampler = av.audio.resampler.AudioResampler(
        format="s16",
        layout="mono",
        rate=sampling_rate,
    )
    raw_buffer = io.BytesIO()
    dtype = np.int16

    with av.open(str(input_file), mode="r") as container:
        if not container.streams.audio:
            raise ValueError(f"No audio stream found in {input_file}")
        for frame in container.decode(audio=0):
            frame.pts = None
            resampled = resampler.resample(frame)
            if resampled:
                for rf in resampled:
                    raw_buffer.write(rf.to_ndarray())

    audio_data = np.frombuffer(raw_buffer.getbuffer(), dtype=dtype)
    return audio_data.astype(np.float32) / 32768.0


def _get_whisper_model(model_size: str = "base"):
    """Load or retrieve cached faster-whisper WhisperModel."""
    if model_size in _cached_whisper_models:
        return _cached_whisper_models[model_size]
    from faster_whisper import WhisperModel

    device = os.environ.get("WHISPER_DEVICE", "auto")
    compute_type = os.environ.get("WHISPER_COMPUTE_TYPE", "default")
    if compute_type == "default" and device in ("cpu", "auto"):
        compute_type = "int8"

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    _cached_whisper_models[model_size] = model
    return model


def transcribe_media_stream(
    media_path: str | Path,
    model_size: str = "base",
    language: str | None = None,
) -> Iterator[tuple[list[dict[str, Any]], str]]:
    """Transcribe an audio or video file and yield progressive timestamped segments and DocLang markup.

    Yields (segments, doclang_markup) tuples as transcription progresses.
    """
    media_path = Path(media_path)
    if not media_path.exists():
        raise FileNotFoundError(f"Media file not found: {media_path}")

    audio_array = decode_media_audio(media_path)
    model = _get_whisper_model(model_size)
    segments_iter, _ = model.transcribe(
        audio_array,
        language=language,
        vad_filter=True,
        beam_size=5,
    )

    collected: list[dict[str, Any]] = []
    for segment in segments_iter:
        seg_dict = {
            "id": segment.id,
            "start": float(segment.start),
            "end": float(segment.end),
            "text": segment.text.strip(),
            "start_formatted": format_timestamp(segment.start),
            "end_formatted": format_timestamp(segment.end),
        }
        collected.append(seg_dict)
        doclang = segments_to_doclang(collected, title=media_path.name)
        yield collected, doclang
