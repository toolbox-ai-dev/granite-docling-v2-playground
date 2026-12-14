"""Unit tests for src/app.py."""

from __future__ import annotations

import tempfile
from pathlib import Path

from app import (
    DEFAULT_MODEL_ID,
    DEFAULT_PROMPT,
    TokenDecoder,
    TokenStreamer,
    _batched,
    _frame,
    _is_mlx,
    _StopRequested,
    clean_model_response,
    download_menu_html,
    empty_state,
    max_new_tokens_for,
    model_label,
    on_close,
    on_edit,
    on_export,
    on_model,
    on_reset,
    prompt_label_html,
    reset_dropzone,
    viewer_frame_html,
    viewer_payload_html,
)


def test_token_decoder():
    class DummyTokenizer:
        all_special_ids = [0, 1, 2]
        added_tokens_decoder = {1: "<special>"}

        def decode(self, token_ids, **kwargs):
            return " ".join(f"t{i}" for i in token_ids)

    tokenizer = DummyTokenizer()
    decoder = TokenDecoder(tokenizer)
    text = decoder.add([10, 11, 12])
    assert text is not None
    assert len(text) > 0


def test_clean_model_response():
    raw = "<doclang><text>Hello world</text></doclang><|end_of_text|>"
    cleaned = clean_model_response(raw)
    assert "<|end_of_text|>" not in cleaned
    assert "<doclang><text>Hello world</text></doclang>" in cleaned


def test_batched():
    tokens = [(f"<token_{i}>", i) for i in range(5)]
    batches = list(_batched(tokens))
    assert len(batches) >= 1
    answer, last_batch = batches[-1]
    assert "<token_4>" in answer


def test_empty_state():
    state = empty_state()
    assert state["source"] == ""
    assert state["pages"] == []
    assert state["status"] == ""
    assert state["tone"] == "idle"
    assert "scratch" in state


def test_frame():
    state = empty_state()
    state["source"] = "test.pdf"
    state["pages"] = [{"path": "p1.png", "doclang": "<doclang><text>Hi</text></doclang>"}]
    doc_state, status, label, payload, error, viewer_html = _frame(state, status="Done", tone="idle")
    assert doc_state["status"] == "Done"
    assert "test.pdf" in label
    assert "Done" in status
    assert "data-markup" in payload
    assert "iframe" in viewer_html

    # Media state frame
    media_state = empty_state()
    media_state["is_media"] = True
    media_state["media_type"] = "video"
    media_state["media_url"] = "/gradio_api/file=video.mp4"
    media_state["source"] = "video.mp4"
    doc_state_m, status_m, label_m, payload_m, error_m, viewer_html_m = _frame(media_state, status="Ready", tone="idle")
    assert "<video" in viewer_html_m
    assert "video.mp4" in viewer_html_m


def test_prompt_label_html():
    html = prompt_label_html()
    assert "Prompt" in html
    assert "cds--label" in html


def test_download_menu_html():
    # Empty state
    empty_html = download_menu_html()
    assert "disabled" in empty_html

    # With files
    with tempfile.TemporaryDirectory() as tmp:
        f1 = Path(tmp) / "doc.json"
        f2 = Path(tmp) / "doc.md"
        f1.write_text("{}")
        f2.write_text("# Doc")
        files = [("JSON", f1), ("Markdown", f2)]
        menu_html = download_menu_html(files)
        assert 'aria-haspopup="menu"' in menu_html
        assert "doc.json" in menu_html
        assert "doc.md" in menu_html


def test_on_model():
    state = empty_state()
    res_state, status, _, _, _, _ = on_model(DEFAULT_MODEL_ID, state)
    assert "selected" in res_state["status"]
    assert "selected" in status


def test_on_reset():
    doc_state, status, label, payload, error, viewer_html, dl_menu, prompt, model = on_reset()
    assert doc_state["source"] == ""
    assert prompt == DEFAULT_PROMPT
    assert model == DEFAULT_MODEL_ID
    assert "disabled" in dl_menu


def test_on_close():
    doc_state, status, label, payload, error, viewer_html, dl_menu = on_close()
    assert doc_state["source"] == ""
    assert "disabled" in dl_menu


def test_reset_dropzone():
    result = reset_dropzone()
    assert result == {"value": None, "__type__": "update"}


def test_model_helpers():
    assert isinstance(model_label("ibm-granite/granite-docling-v2-500m"), str)
    assert max_new_tokens_for("ibm-granite/granite-docling-v2-500m") > 0
    assert _is_mlx("ibm-granite/granite-docling-v2-500m-mlx")
    assert not _is_mlx("ibm-granite/granite-docling-v2-500m")


def test_stop_requested():
    stop = _StopRequested("stop_test_key")
    # No request yet
    assert not stop(None, None)


def test_viewer_html_helpers():
    frame = viewer_frame_html()
    assert "iframe" in frame
    assert "vw-viewer-frame" in frame

    payload = viewer_payload_html(empty_state())
    assert "vw-viewer-payload" in payload


def test_token_streamer():
    import torch

    class DummyTokenizer:
        all_special_ids = [0, 1, 2]
        added_tokens_decoder = {1: "<special>"}

        def decode(self, token_ids, **kwargs):
            return " ".join(f"t{i}" for i in token_ids)

    tokenizer = DummyTokenizer()
    streamer = TokenStreamer(tokenizer)
    # First put is prompt_seen
    streamer.put(torch.tensor([1, 2, 3]))
    # Next put is actual tokens
    streamer.put(torch.tensor([10, 11]))
    streamer.end()
    tokens = list(streamer)
    assert len(tokens) >= 1


def test_session_dir():
    from app import _session_dir

    s_dir = _session_dir()
    assert s_dir.is_dir()
    # Cleaning up previous
    s_dir2 = _session_dir(str(s_dir))
    assert s_dir2.is_dir()
    assert s_dir2 != s_dir


def test_on_upload():
    from PIL import Image

    from app import on_upload

    with tempfile.TemporaryDirectory() as tmp:
        img_path = Path(tmp) / "test.png"
        Image.new("RGB", (100, 100), color="white").save(img_path)

        state = empty_state()
        frames = list(on_upload(str(img_path), state))
        assert len(frames) >= 1
        doc_state, status, label, payload, error, viewer_html = frames[-1]
        assert doc_state["source"] == "test.png"
        assert len(doc_state["pages"]) == 1
        assert "1 page ready" in status
        assert error == ""

        # Upload media file (mp4)
        video_path = Path(tmp) / "test.mp4"
        video_path.write_bytes(b"dummy mp4 video data")
        video_frames = list(on_upload(str(video_path), state))
        assert len(video_frames) >= 1
        video_state, video_status, _, _, _, video_html = video_frames[-1]
        assert video_state["is_media"] is True
        assert video_state["media_type"] == "video"
        assert "Video" in video_status
        assert "<video" in video_html

        # Upload empty (reset)
        reset_frames = list(on_upload(None, doc_state))
        assert len(reset_frames) == 1
        assert reset_frames[0][0] == doc_state

        # Upload unsupported file
        txt_path = Path(tmp) / "invalid.txt"
        txt_path.write_text("Hello")
        err_frames = list(on_upload(str(txt_path), state))
        assert len(err_frames) >= 1
        doc_state_err, status_err, label_err, payload_err, error_err, _ = err_frames[-1]
        assert error_err != ""
        assert "Unsupported" in error_err


def test_on_convert():
    from unittest.mock import patch

    from app import on_convert

    # Empty pages
    empty = empty_state()
    frames = list(on_convert("<doclang>", empty))
    assert len(frames) == 1
    assert "Drop a document first" in frames[0][1]

    # Converting with mock generator
    def mock_generate(*args, **kwargs):
        yield "<doclang><p>Output</p></doclang>", [("<doclang><p>Output</p></doclang>", 1)]

    with tempfile.TemporaryDirectory() as tmp:
        state = {
            "source": "page.png",
            "scratch": tmp,
            "pages": [{"page_no": 1, "path": "", "doclang": ""}],
            "total": 1,
            "status": "",
            "tone": "idle",
        }
        with patch("app._is_mlx", return_value=True), patch(
            "app.generate_doclang_mlx", side_effect=mock_generate
        ):
            frames = list(on_convert("<doclang>", state))
            assert len(frames) >= 1
            final_state = frames[-1][0]
            assert final_state["complete"] is True
            assert "<doclang>" in final_state["pages"][0]["doclang"]


def test_on_stop():
    from unittest.mock import MagicMock

    from app import _stop_requested, on_stop

    request = MagicMock()
    request.session_hash = "mock_session_123"
    on_stop(request)
    assert _stop_requested("mock_session_123")


def test_package_init():
    import src
    import src.themes

    assert src.__version__ == "0.1.0"
    assert src.themes is not None


def test_demo_instance():
    from app import demo

    assert demo is not None
    assert demo.title is not None


def test_on_export():
    # Empty state / no pages
    menu, status = on_export(empty_state())
    assert "disabled" in menu

    with tempfile.TemporaryDirectory() as tmp_dir:
        state = {
            "source": "document.pdf",
            "scratch": tmp_dir,
            "pages": [{"path": "", "doclang": "<doclang><p>Test</p></doclang>"}],
            "status": "Ready",
            "tone": "idle",
        }
        menu_html, status = on_export(state)
        assert "document.dclx" in menu_html
        assert "document.json" in menu_html
        assert "document.html" in menu_html
        assert "document.md" in menu_html


def _converted_state(tmp_dir: str, *, complete: bool = True) -> dict:
    return {
        "source": "document.pdf",
        "scratch": tmp_dir,
        "pages": [
            {"path": "", "doclang": "<doclang><p>One</p></doclang>", "tokens": [("<p>", 1)]},
            {"path": "", "doclang": "<doclang><p>Two</p></doclang>", "tokens": []},
        ],
        "complete": complete,
        "status": "Ready",
        "tone": "idle",
    }


def test_on_edit_replaces_the_pages():
    with tempfile.TemporaryDirectory() as tmp_dir:
        state = _converted_state(tmp_dir)
        edited, status = on_edit("<doclang><p>One!</p><page_break/><p>Two</p></doclang>", state)
        assert [p["doclang"] for p in edited["pages"]] == [
            "<doclang><p>One!</p></doclang>",
            "<doclang><p>Two</p></doclang>",
        ]
        assert edited["pages"][0]["tokens"] == []
        assert "Edited" in status
        # The next export carries the edit.
        menu, _ = on_export(edited)
        assert "document.dclx" in menu


def test_on_edit_ignored_unless_a_conversion_is_complete():
    import gradio as gr

    with tempfile.TemporaryDirectory() as tmp_dir:
        running = _converted_state(tmp_dir, complete=False)
        assert on_edit("<doclang><p>x</p></doclang>", running) == (running, gr.skip())
        done = _converted_state(tmp_dir)
        assert on_edit("", done) == (done, gr.skip())
        media = {**done, "is_media": True}
        assert on_edit("<doclang><p>x</p></doclang>", media) == (media, gr.skip())
        assert on_edit("<doclang><p>x</p></doclang>", empty_state())[0] == empty_state()


def test_on_edit_reports_a_document_that_is_not_doclang():
    with tempfile.TemporaryDirectory() as tmp_dir:
        state = _converted_state(tmp_dir)
        unchanged, status = on_edit("<html/>", state)
        assert unchanged is state
        assert "st-error" in status


def test_viewer_url_allows_editing():
    assert "editing=on" in viewer_frame_html()


def test_convert_stop_and_error():
    from unittest.mock import patch

    from app import _convert, _stop_requests

    state = {
        "source": "doc.pdf",
        "scratch": "/tmp",
        "pages": [{"page_no": 1, "path": "p1.png", "doclang": ""}],
        "total": 1,
        "status": "",
        "tone": "idle",
    }

    # Exception inside generate_doclang
    def mock_fail(*args, **kwargs):
        raise RuntimeError("Model runtime failure")

    with patch("app.generate_doclang", side_effect=mock_fail):
        frames = list(_convert("<doclang>", state, "test-model", "test_key"))
        assert len(frames) >= 2
        last_state, status, _, _, _, _ = frames[-1]
        assert "Page 1 failed" in status

    # Stop requested during conversion
    def mock_stream(*args, **kwargs):
        _stop_requests.add("stop_key_1")
        yield "<doclang><p>Partial", []

    with patch("app.generate_doclang", side_effect=mock_stream):
        frames = list(_convert("<doclang>", state, "test-model", "stop_key_1"))
        assert len(frames) >= 1
        last_state, status, _, _, _, _ = frames[-1]
        assert "Stopped" in status

    # Media conversion
    media_state = {
        "source": "clip.mp4",
        "scratch": "/tmp",
        "is_media": True,
        "media_type": "video",
        "media_url": "/gradio_api/file=clip.mp4",
        "pages": [{"page_no": 1, "path": "clip.mp4", "doclang": ""}],
        "total": 1,
        "status": "",
        "tone": "idle",
        "segments": [],
    }

    def mock_transcribe(path):
        yield [{"start": 0.0, "end": 2.0, "text": "Clip speech"}], "<doclang><text>[00:00 - 00:02] Clip speech</text></doclang>"

    with patch("app.transcribe_media_stream", side_effect=mock_transcribe):
        m_frames = list(_convert("", media_state, "default", "key_media"))
        assert len(m_frames) >= 1
        m_last_state, m_status, _, _, _, m_viewer = m_frames[-1]
        assert m_last_state["complete"] is True
        assert len(m_last_state["segments"]) == 1
        assert "Transcribed" in m_status


def test_on_youtube(tmp_path):
    from unittest.mock import patch

    import gradio as gr
    import pytest

    from app import on_youtube

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"dummy mp4 video data")
    url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

    # Downloads, then opens the file like an upload: ready to be transcribed.
    with patch("app.download_youtube", return_value=iter([(0.5, None), (1.0, video)])):
        frames = list(on_youtube(url, empty_state()))
    assert "Downloading" in frames[0][1]
    assert any("50%" in frame[1] for frame in frames)
    final_state, final_status = frames[-1][0], frames[-1][1]
    assert final_state["is_media"] is True
    assert final_state["source"] == "clip.mp4"
    assert "transcribing" in final_status

    # Playlists and empty input show the reason and raise, which stops the chained conversion.
    for bad in ["https://www.youtube.com/playlist?list=PL1234567890", ""]:
        gen = on_youtube(bad, empty_state())
        error_frame = next(gen)
        assert error_frame[4] != ""  # the error bar
        with pytest.raises(gr.Error):
            next(gen)


def test_on_upload_keeps_the_original():
    from PIL import Image

    from app import on_upload

    with tempfile.TemporaryDirectory() as tmp:
        img_path = Path(tmp) / "scan.png"
        Image.new("RGB", (40, 40), color="white").save(img_path)
        state = list(on_upload(str(img_path), empty_state()))[-1][0]
        assert Path(state["original"]).read_bytes() == img_path.read_bytes()
        assert Path(state["original"]).parent.name == "original"


def test_save_and_restore_round_trip():
    from PIL import Image

    from app import on_restore, on_upload

    with tempfile.TemporaryDirectory() as tmp:
        img_path = Path(tmp) / "scan.png"
        Image.new("RGB", (40, 40), color="white").save(img_path)
        state = list(on_upload(str(img_path), empty_state()))[-1][0]
        state["pages"][0]["doclang"] = "<doclang><text>Hi</text></doclang>"
        state["complete"] = True
        state["model"] = DEFAULT_MODEL_ID

        # Download offers the session next to the formats
        menu, _ = on_export(state)
        assert "scan.dcsession" in menu
        bundle = Path(state["scratch"]) / "export" / "scan.dcsession"
        assert bundle.is_file()

        restored, status, label, payload, error, viewer_html = on_restore(str(bundle), empty_state())
        assert error == ""
        assert "Restored scan.png" in status
        assert restored["complete"] is True
        assert restored["scratch"] != state["scratch"]
        assert Path(restored["original"]).read_bytes() == img_path.read_bytes()
        assert "&lt;text&gt;Hi&lt;/text&gt;" in payload
        assert "scan.png" in label

        # What Download and OpenRAG read is there again
        menu, _ = on_export(restored)
        for suffix in ("dclx", "json", "html", "md", "dcsession"):
            assert f"scan.{suffix}" in menu


def test_on_restore_bad_file_keeps_the_document():
    from app import on_restore

    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "bad.dcsession"
        bad.write_bytes(b"not a zip")
        previous = _converted_state(tmp)
        kept, status, _, _, error, _ = on_restore(str(bad), previous)
        assert kept["pages"] == previous["pages"]
        assert error != ""

        # The empty upload Gradio sends after a reset keeps it too
        assert on_restore(None, previous)[0]["pages"] == previous["pages"]


def test_head_script_reports_edits_the_way_gradio_listens():
    """Gradio's Textbox only tells the app of an edit on `keypress`; `input` alone updates the box and goes nowhere."""
    head = (Path(__file__).resolve().parent.parent / "src" / "app_head.html").read_text(encoding="utf-8")
    report = head[head.index("const reportEdit") :]
    report = report[: report.index("};")]
    assert 'new Event("input"' in report
    assert 'new KeyboardEvent("keypress"' in report
