"""Unit tests for src/media_transcribe.py."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from media_transcribe import (
    AUDIO_SUFFIXES,
    VIDEO_SUFFIXES,
    format_timestamp,
    is_audio,
    is_media,
    is_video,
    render_media_viewer_html,
    segments_to_doclang,
    transcribe_media_stream,
)


def test_suffixes_and_detectors():
    for ext in [".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac"]:
        assert ext in AUDIO_SUFFIXES
        assert is_audio(f"file{ext}")
        assert is_media(f"file{ext}")
        assert not is_video(f"file{ext}")

    for ext in [".mp4", ".avi", ".mov", ".webm", ".mkv"]:
        assert ext in VIDEO_SUFFIXES
        assert is_video(f"file{ext}")
        assert is_media(f"file{ext}")
        assert not is_audio(f"file{ext}")

    assert not is_media("document.pdf")
    assert not is_media("page.png")


def test_format_timestamp():
    assert format_timestamp(-5.0) == "00:00"
    assert format_timestamp(0.0) == "00:00"
    assert format_timestamp(45.2) == "00:45"
    assert format_timestamp(75.0) == "01:15"
    assert format_timestamp(3665.0) == "01:01:05"


def test_segments_to_doclang():
    segments = [
        {"start": 0.0, "end": 3.5, "text": "Hello world.", "start_formatted": "00:00", "end_formatted": "00:03"},
        {"start": 3.5, "end": 7.2, "text": "Second line.", "start_formatted": "00:03", "end_formatted": "00:07"},
    ]
    doclang = segments_to_doclang(segments, title="test_audio.mp3")
    assert "<doclang>" in doclang
    assert "</doclang>" in doclang
    assert "Transcript: test_audio.mp3" in doclang
    assert "[00:00 - 00:03] Hello world." in doclang
    assert "[00:03 - 00:07] Second line." in doclang


def test_render_media_viewer_html():
    segments = [
        {"start": 1.2, "end": 4.5, "text": "Testing video speech recognition."},
    ]
    # Video
    video_html = render_media_viewer_html("/gradio_api/file=test.mp4", is_video_file=True, segments=segments, complete=True, media_filename="test.mp4")
    assert "<video" in video_html
    assert "vw-active-media" in video_html
    assert "Testing video speech recognition." in video_html
    assert "Complete" in video_html

    # Audio
    audio_html = render_media_viewer_html("/gradio_api/file=test.wav", is_video_file=False, segments=[], complete=False, media_filename="test.wav")
    assert "<audio" in audio_html
    assert "Audio Track" in audio_html
    assert "Transcribing" in audio_html


def _create_valid_wav(path: Path):
    import struct
    import wave
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        samples = [0] * 1600
        wav_file.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def test_decode_media_audio():
    from media_transcribe import decode_media_audio

    with tempfile.TemporaryDirectory() as tmp:
        audio_file = Path(tmp) / "sample.wav"
        _create_valid_wav(audio_file)
        arr = decode_media_audio(audio_file)
        assert len(arr) == 1600
        assert arr.dtype.name == "float32"


def test_transcribe_media_stream():
    with tempfile.TemporaryDirectory() as tmp:
        audio_file = Path(tmp) / "speech.wav"
        _create_valid_wav(audio_file)

        mock_seg = MagicMock()
        mock_seg.id = 1
        mock_seg.start = 0.0
        mock_seg.end = 2.5
        mock_seg.text = " Transcribed text segment. "

        mock_model = MagicMock()
        mock_model.transcribe.return_value = ([mock_seg], None)

        with patch("media_transcribe._get_whisper_model", return_value=mock_model):
            chunks = list(transcribe_media_stream(audio_file))
            assert len(chunks) == 1
            segs, doclang = chunks[0]
            assert len(segs) == 1
            assert segs[0]["text"] == "Transcribed text segment."
            assert "<doclang>" in doclang
            assert "speech.wav" in doclang

    # Non-existent file raises FileNotFoundError
    import pytest
    with pytest.raises(FileNotFoundError):
        list(transcribe_media_stream("non_existent_file.mp3"))


def test_get_whisper_model_caching():
    import os

    from media_transcribe import _get_whisper_model

    mock_instance = MagicMock()
    with patch.dict(os.environ, {"WHISPER_DEVICE": "cpu", "WHISPER_COMPUTE_TYPE": "int8"}), patch(
        "faster_whisper.WhisperModel", return_value=mock_instance
    ) as mock_cls:
        m1 = _get_whisper_model("tiny_test")
        assert m1 == mock_instance
        mock_cls.assert_called_once_with("tiny_test", device="cpu", compute_type="int8")

        # Second call uses cache
        m2 = _get_whisper_model("tiny_test")
        assert m2 == m1
        assert mock_cls.call_count == 1
