"""Download a single YouTube video into a configured folder, as input for the media transcription.

The folder comes from the ``YOUTUBE_DOWNLOAD_DIR`` environment variable (``.env``); relative paths are
resolved against the project root. Only single-video URLs are accepted: playlists are refused.
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Iterator
from pathlib import Path
from queue import Queue
from threading import Thread
from urllib.parse import parse_qs, urlsplit

import yt_dlp

from media_transcribe import is_media

APP_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOWNLOAD_DIR = APP_ROOT / ".cache" / "youtube_downloads"

_YOUTUBE_HOSTS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtube-nocookie.com",
        "www.youtube-nocookie.com",
    }
)
_SHORT_HOSTS = frozenset({"youtu.be", "www.youtu.be"})
_VIDEO_PATH_PREFIXES = frozenset({"shorts", "live", "embed", "v"})
_VIDEO_ID = re.compile(r"^[\w-]{11}$")
# Best MP4 video + M4A audio, merged by ffmpeg, as `yt-dlp -f "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]"`.
_FORMAT_MERGED = "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]"
# Without ffmpeg nothing can be merged: a single file with video and audio if there is one, else just the audio
# (many videos only have separate streams), which is all the transcript needs.
_FORMAT_SINGLE = "b[ext=mp4]/ba[ext=m4a]/ba"
_FFMPEG_FALLBACK_DIRS = ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin")


class YouTubeError(ValueError):
    """The URL is not a single YouTube video, or its download failed."""


def download_dir() -> Path:
    """The folder videos are downloaded into: `YOUTUBE_DOWNLOAD_DIR`, else `.cache/youtube_downloads`."""
    configured = os.environ.get("YOUTUBE_DOWNLOAD_DIR", "").strip()
    if not configured:
        return DEFAULT_DOWNLOAD_DIR
    path = Path(configured).expanduser()
    return path if path.is_absolute() else APP_ROOT / path


def find_ffmpeg() -> str | None:
    """The path of ffmpeg, from PATH or the usual install folders (a GUI-launched app may lack Homebrew's)."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    for folder in _FFMPEG_FALLBACK_DIRS:
        candidate = Path(folder) / "ffmpeg"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def is_youtube_url(text: str) -> bool:
    """True if `text` is a URL of a single YouTube video (not a playlist)."""
    try:
        parse_video_url(text)
    except YouTubeError:
        return False
    return True


def parse_video_url(text: str) -> str:
    """The canonical watch URL of the single video `text` points to; YouTubeError for anything else."""
    url = (text or "").strip()
    if not url:
        raise YouTubeError("Paste a YouTube video URL.")
    if "://" not in url:
        url = f"https://{url}"
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    segments = [segment for segment in parts.path.split("/") if segment]

    video_id = ""
    if parts.scheme not in {"http", "https"} or not (host in _YOUTUBE_HOSTS or host in _SHORT_HOSTS):
        raise YouTubeError("Not a YouTube URL.")
    if host in _SHORT_HOSTS:
        video_id = segments[0] if segments else ""
    elif segments[:1] == ["playlist"]:
        raise YouTubeError("Playlists are not supported — paste the URL of a single video.")
    elif segments[:1] == ["watch"]:
        video_id = parse_qs(parts.query).get("v", [""])[0]
    elif len(segments) == 2 and segments[0] in _VIDEO_PATH_PREFIXES:
        video_id = segments[1]

    if not _VIDEO_ID.match(video_id):
        raise YouTubeError("This is not the URL of a single YouTube video.")
    return f"https://www.youtube.com/watch?v={video_id}"


def download_youtube(url: str, dest_dir: str | Path | None = None) -> Iterator[tuple[float | None, Path | None]]:
    """Download the video at `url`, yielding ``(fraction, None)`` while it runs and ``(1.0, path)`` at the end.

    `fraction` is None until the size is known. Raises YouTubeError for an invalid URL or a failed download.
    """
    video_url = parse_video_url(url)
    dest = Path(dest_dir) if dest_dir else download_dir()
    dest.mkdir(parents=True, exist_ok=True)
    events: Queue = Queue()

    def on_progress(data: dict) -> None:
        if data.get("status") != "downloading":
            return
        total = data.get("total_bytes") or data.get("total_bytes_estimate")
        events.put(("progress", data["downloaded_bytes"] / total if total else None))

    ffmpeg = find_ffmpeg()
    options = {
        "format": _FORMAT_MERGED if ffmpeg else _FORMAT_SINGLE,
        "merge_output_format": "mp4",
        "outtmpl": str(dest / "%(title).100B-%(id)s.%(ext)s"),
        "restrictfilenames": True,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "no_color": True,
        "progress_hooks": [on_progress],
    }
    if ffmpeg:
        options["ffmpeg_location"] = ffmpeg

    def run() -> None:
        try:
            with yt_dlp.YoutubeDL(options) as ydl:
                info = ydl.extract_info(video_url, download=True)
                downloads = info.get("requested_downloads") or []
                path = Path(downloads[0]["filepath"]) if downloads else Path(ydl.prepare_filename(info))
            events.put(("done", path))
        except Exception as exc:  # yt-dlp raises its own DownloadError, but also network and OS errors
            events.put(("error", exc))

    Thread(target=run, daemon=True).start()
    while True:
        kind, value = events.get()
        if kind == "progress":
            yield value, None
        elif kind == "done":
            if not is_media(value):
                raise YouTubeError(f"Downloaded {value.name}, which is not a supported audio or video file.")
            yield 1.0, value
            return
        else:
            message = str(value).removeprefix("ERROR: ").strip()
            raise YouTubeError(message or value.__class__.__name__) from value
