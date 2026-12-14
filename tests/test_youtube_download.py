"""Tests for the YouTube downloader: URL validation and the download generator (yt-dlp mocked)."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from youtube_download import (
    DEFAULT_DOWNLOAD_DIR,
    YouTubeError,
    download_dir,
    download_youtube,
    is_youtube_url,
    parse_video_url,
)

VIDEO = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


@pytest.mark.parametrize(
    "url",
    [
        VIDEO,
        "https://youtu.be/dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ?t=42",
        "https://m.youtube.com/watch?v=dQw4w9WgXcQ&t=1s",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ",
        "https://www.youtube.com/live/dQw4w9WgXcQ",
        "https://www.youtube.com/embed/dQw4w9WgXcQ",
        "www.youtube.com/watch?v=dQw4w9WgXcQ",
        "  https://www.youtube.com/watch?v=dQw4w9WgXcQ  ",
    ],
)
def test_parse_video_url_accepts_single_videos(url):
    assert parse_video_url(url) == VIDEO
    assert is_youtube_url(url)


def test_parse_video_url_drops_playlist_context_of_a_video():
    # A video opened from a playlist is still a single video: only the video is downloaded.
    assert parse_video_url(f"{VIDEO}&list=PL1234567890&index=2") == VIDEO


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/playlist?list=PL1234567890",
        "https://www.youtube.com/watch?list=PL1234567890",
        "https://www.youtube.com/@channel",
        "https://www.youtube.com/",
        "https://example.com/watch?v=dQw4w9WgXcQ",
        "https://notyoutube.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com.evil.com/watch?v=dQw4w9WgXcQ",
        "ftp://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://www.youtube.com/watch?v=short",
        "https://youtu.be/",
        "not a url",
        "",
        "   ",
    ],
)
def test_parse_video_url_rejects_everything_else(url):
    with pytest.raises(YouTubeError):
        parse_video_url(url)
    assert not is_youtube_url(url)


def test_playlist_message_is_explicit():
    with pytest.raises(YouTubeError, match="Playlists are not supported"):
        parse_video_url("https://www.youtube.com/playlist?list=PL1234567890")


def test_download_dir_default_and_env(monkeypatch, tmp_path):
    monkeypatch.delenv("YOUTUBE_DOWNLOAD_DIR", raising=False)
    assert download_dir() == DEFAULT_DOWNLOAD_DIR

    monkeypatch.setenv("YOUTUBE_DOWNLOAD_DIR", str(tmp_path / "videos"))
    assert download_dir() == tmp_path / "videos"

    monkeypatch.setenv("YOUTUBE_DOWNLOAD_DIR", "relative/videos")
    assert download_dir().is_absolute()
    assert download_dir().parts[-2:] == ("relative", "videos")


def _fake_ydl(filepath: Path | None, error: Exception | None = None, hooks_total: int | None = 100):
    """A stand-in for yt_dlp.YoutubeDL that reports progress, then returns info for `filepath`."""

    def factory(options):
        ydl = MagicMock()
        ydl.__enter__.return_value = ydl

        def extract_info(url, download):
            if error:
                raise error
            hook = options["progress_hooks"][0]
            hook({"status": "downloading", "downloaded_bytes": 50, "total_bytes": hooks_total})
            hook({"status": "finished", "downloaded_bytes": 100, "total_bytes": hooks_total})
            return {"requested_downloads": [{"filepath": str(filepath)}]}

        ydl.extract_info.side_effect = extract_info
        factory.options = options
        return ydl

    return factory


def test_download_youtube_yields_progress_then_path(tmp_path):
    target = tmp_path / "video.mp4"
    with patch("youtube_download.yt_dlp.YoutubeDL", _fake_ydl(target)) as factory:
        events = list(download_youtube(VIDEO, tmp_path))
    assert events == [(0.5, None), (1.0, target)]
    assert factory.options["noplaylist"] is True
    assert factory.options["outtmpl"].startswith(str(tmp_path))


def test_download_youtube_unknown_size_has_no_fraction(tmp_path):
    target = tmp_path / "video.mp4"
    with patch("youtube_download.yt_dlp.YoutubeDL", _fake_ydl(target, hooks_total=None)):
        events = list(download_youtube(VIDEO, tmp_path))
    assert events[0] == (None, None)


def test_download_youtube_creates_missing_folder(tmp_path):
    dest = tmp_path / "nested" / "downloads"
    with patch("youtube_download.yt_dlp.YoutubeDL", _fake_ydl(dest / "video.mp4")):
        list(download_youtube(VIDEO, dest))
    assert dest.is_dir()


def test_download_youtube_uses_env_folder_by_default(monkeypatch, tmp_path):
    monkeypatch.setenv("YOUTUBE_DOWNLOAD_DIR", str(tmp_path / "from-env"))
    with patch("youtube_download.yt_dlp.YoutubeDL", _fake_ydl(tmp_path / "video.mp4")):
        list(download_youtube(VIDEO))
    assert (tmp_path / "from-env").is_dir()


def test_download_youtube_wraps_download_errors(tmp_path):
    with patch(
        "youtube_download.yt_dlp.YoutubeDL",
        _fake_ydl(None, error=RuntimeError("ERROR: Video unavailable")),
    ):
        with pytest.raises(YouTubeError, match="Video unavailable"):
            list(download_youtube(VIDEO, tmp_path))


def test_download_youtube_rejects_non_media_result(tmp_path):
    with patch("youtube_download.yt_dlp.YoutubeDL", _fake_ydl(tmp_path / "video.txt")):
        with pytest.raises(YouTubeError, match="not a supported"):
            list(download_youtube(VIDEO, tmp_path))


def test_download_youtube_rejects_invalid_url_before_downloading(tmp_path):
    with patch("youtube_download.yt_dlp.YoutubeDL") as ydl:
        with pytest.raises(YouTubeError):
            list(download_youtube("https://www.youtube.com/playlist?list=PL1234567890", tmp_path))
    ydl.assert_not_called()


def test_download_youtube_merges_video_and_audio_with_ffmpeg(tmp_path):
    with (
        patch("youtube_download.find_ffmpeg", return_value="/usr/bin/ffmpeg"),
        patch("youtube_download.yt_dlp.YoutubeDL", _fake_ydl(tmp_path / "video.mp4")) as factory,
    ):
        list(download_youtube(VIDEO, tmp_path))
    assert factory.options["format"] == "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]"
    assert factory.options["merge_output_format"] == "mp4"
    assert factory.options["ffmpeg_location"] == "/usr/bin/ffmpeg"


def test_download_youtube_without_ffmpeg_takes_a_single_file(tmp_path):
    with (
        patch("youtube_download.find_ffmpeg", return_value=None),
        patch("youtube_download.yt_dlp.YoutubeDL", _fake_ydl(tmp_path / "video.m4a")) as factory,
    ):
        list(download_youtube(VIDEO, tmp_path))
    assert factory.options["format"] == "b[ext=mp4]/ba[ext=m4a]/ba"
    assert "ffmpeg_location" not in factory.options
