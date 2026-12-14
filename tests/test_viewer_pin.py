"""Unit tests for src/viewer_pin.py."""

from __future__ import annotations

import io
import tarfile
import tempfile
from pathlib import Path
from unittest.mock import patch

from viewer_pin import _CONFIG_JS, prepare_viewer


def test_prepare_viewer_cached():
    with tempfile.TemporaryDirectory() as tmp_dir:
        cache_root = Path(tmp_dir)
        commit = "dummy_commit_123"
        dest = cache_root / commit
        dest.mkdir(parents=True)
        (dest / "index.html").write_text("<!DOCTYPE html><html></html>", encoding="utf-8")

        result = prepare_viewer(cache_root, commit=commit)
        assert result == dest
        assert (dest / "config.js").is_file()
        assert "DOCLANG_CONFIG" in (dest / "config.js").read_text(encoding="utf-8")


def test_prepare_viewer_download_and_extract():
    with tempfile.TemporaryDirectory() as tmp_dir:
        cache_root = Path(tmp_dir)
        commit = "test_download_commit"

        # Create a mock tar.gz containing index.html
        tar_buffer = io.BytesIO()
        with tarfile.open(fileobj=tar_buffer, mode="w:gz") as tar:
            html_bytes = b"<!DOCTYPE html><html><body>Viewer</body></html>"
            info = tarfile.TarInfo(name="viewer-test_download_commit/index.html")
            info.size = len(html_bytes)
            tar.addfile(info, io.BytesIO(html_bytes))
        tar_buffer.seek(0)

        class MockResponse:
            def __enter__(self):
                return tar_buffer

            def __exit__(self, *args):
                pass

        with patch("urllib.request.urlopen", return_value=MockResponse()):
            result = prepare_viewer(cache_root, commit=commit)
            assert result is not None
            assert (result / "index.html").is_file()
            assert (result / "config.js").is_file()
            assert (result / "VERSION").read_text(encoding="utf-8").strip() == commit


def test_prepare_viewer_download_failure():
    with tempfile.TemporaryDirectory() as tmp_dir:
        cache_root = Path(tmp_dir)
        commit = "failed_commit"

        with patch("urllib.request.urlopen", side_effect=OSError("Network error")):
            result = prepare_viewer(cache_root, commit=commit)
            assert result is None


def test_config_js_styles():
    assert "DOCLANG_CONFIG" in _CONFIG_JS
    assert "border-radius: 0" in _CONFIG_JS
    assert "IBM Plex Sans" in _CONFIG_JS


def test_config_js_makes_conversions_editable():
    # viewer_edit.js rides along with config.js, and tells the host about edits.
    assert "doclang-viewer:edited" in _CONFIG_JS
    assert '"editing.ocr": "never"' in _CONFIG_JS


def test_save_keeps_the_state_in_memory():
    # Save does not write a file: the viewer's own download of a live document is not called from it.
    save = _CONFIG_JS.split('button.id === "btn-save"')[1].split("} else {")[0]
    assert "downloadCatalogFile" not in save
    assert "entry.dirty = false" in save


def test_config_js_colours_the_raw_view():
    assert "highlightRawView" in _CONFIG_JS
    assert "window.appendEditorBackdropText" in _CONFIG_JS
