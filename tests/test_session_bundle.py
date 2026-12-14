"""Unit tests for src/session_bundle.py."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image

import session_bundle
from doc_export import export_document
from session_bundle import SessionError, load_session, save_session

DOCLANG = [
    "<doclang><text>One</text></doclang>",
    "<doclang><text>Two</text></doclang>",
]


def _state(tmp: Path) -> dict:
    scratch = tmp / "scratch"
    (scratch / "original").mkdir(parents=True)
    original = scratch / "original" / "book.pdf"
    original.write_bytes(b"%PDF-1.4 fake")
    pages = []
    for n, doclang in enumerate(DOCLANG, start=1):
        image = scratch / f"page-{n:03d}.png"
        Image.new("RGB", (20, 30), "white").save(image)
        pages.append(
            {"page_no": n, "path": str(image), "doclang": doclang, "written": doclang, "tokens": [["<text>", n]]}
        )
    return {
        "pages": pages,
        "total": 5,
        "source": "book.pdf",
        "scratch": str(scratch),
        "original": str(original),
        "model": "ibm-granite/granite-docling-v2-500m",
        "complete": True,
        "is_media": False,
        "media_type": "",
        "media_url": "",
        "segments": [],
    }


def test_round_trip_keeps_original_pages_and_doclang(tmp_path):
    state = _state(tmp_path)
    bundle = save_session(state, tmp_path / "out", name="book")
    assert bundle.name == "book.dcsession"

    restored = load_session(bundle, tmp_path / "restored")
    assert restored["complete"] is True
    assert restored["source"] == "book.pdf"
    assert restored["total"] == 5
    assert restored["model"] == state["model"]
    assert Path(restored["original"]).read_bytes() == b"%PDF-1.4 fake"
    assert [p["doclang"] for p in restored["pages"]] == DOCLANG
    assert [p["tokens"] for p in restored["pages"]] == [[["<text>", 1]], [["<text>", 2]]]
    for page in restored["pages"]:
        assert Path(page["path"]).is_file()
        assert str(tmp_path / "restored") in page["path"]


def test_restored_state_exports_like_the_original(tmp_path):
    state = _state(tmp_path)
    restored = load_session(save_session(state, tmp_path / "out"), tmp_path / "restored")
    for fmt in ("md", "json", "html", "dclx"):
        before = export_document(state["pages"], fmt, tmp_path / "a", name="book")
        after = export_document(restored["pages"], fmt, tmp_path / "b", name="book")
        assert before.name == after.name
        if fmt in ("md", "json"):
            assert before.read_text(encoding="utf-8") == after.read_text(encoding="utf-8")
        else:
            assert after.stat().st_size > 0


def test_media_round_trip(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    media = scratch / "talk.mp3"
    media.write_bytes(b"fake audio")
    segments = [{"start": 0.0, "end": 1.5, "text": "Hello"}]
    state = {
        "pages": [{"page_no": 1, "path": str(media), "doclang": DOCLANG[0], "is_media": True}],
        "total": 1,
        "source": "talk.mp3",
        "scratch": str(scratch),
        "original": str(media),
        "complete": True,
        "is_media": True,
        "media_type": "audio",
        "segments": segments,
    }
    restored = load_session(save_session(state, tmp_path / "out"), tmp_path / "restored")
    assert restored["is_media"] is True
    assert restored["media_type"] == "audio"
    assert restored["segments"] == segments
    assert Path(restored["original"]).read_bytes() == b"fake audio"
    assert restored["pages"][0]["path"] == restored["original"]
    assert restored["media_url"] == f"/gradio_api/file={restored['original']}"


def test_save_needs_pages(tmp_path):
    with pytest.raises(SessionError):
        save_session({"pages": []}, tmp_path)


def test_save_without_original_still_restores(tmp_path):
    state = _state(tmp_path)
    state["original"] = ""
    restored = load_session(save_session(state, tmp_path / "out"), tmp_path / "restored")
    assert restored["original"] == ""
    assert [p["doclang"] for p in restored["pages"]] == DOCLANG


def _bundle(path: Path, manifest: dict | str, members: dict[str, bytes] | None = None) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", manifest if isinstance(manifest, str) else json.dumps(manifest))
        for name, data in (members or {}).items():
            archive.writestr(name, data)
    return path


def _manifest(**changes) -> dict:
    return {
        "format": session_bundle.FORMAT,
        "version": session_bundle.VERSION,
        "source": "x.png",
        "pages": [{"page_no": 1, "doclang": DOCLANG[0], "image": False}],
        **changes,
    }


@pytest.mark.parametrize(
    ("manifest", "message"),
    [
        ("not json", "manifest"),
        ([], "Not a session"),
        (_manifest(format="other"), "Not a session"),
        (_manifest(version=99), "version"),
        (_manifest(pages=[]), "no pages"),
        (_manifest(pages=["x"]), "malformed"),
        (_manifest(original="payload.exe"), "unsupported"),
    ],
)
def test_rejects_bad_manifests(tmp_path, manifest, message):
    bundle = _bundle(tmp_path / "bad.dcsession", manifest, {"original/payload.exe": b"x"})
    with pytest.raises(SessionError, match=f"(?i){message}"):
        load_session(bundle, tmp_path / "restored")


def test_rejects_a_file_that_is_not_a_zip(tmp_path):
    bad = tmp_path / "bad.dcsession"
    bad.write_bytes(b"nope")
    with pytest.raises(SessionError):
        load_session(bad, tmp_path / "restored")


def test_member_names_cannot_leave_the_scratch_dir(tmp_path):
    bundle = _bundle(
        tmp_path / "evil.dcsession",
        _manifest(original="../../escape.png", pages=[{"doclang": DOCLANG[0], "image": True}]),
        {"original/escape.png": b"x", "pages/page-001.png": b"x", "../escape.png": b"evil"},
    )
    restored = load_session(bundle, tmp_path / "restored")
    assert Path(restored["original"]).parent == tmp_path / "restored" / "original"
    assert not (tmp_path / "escape.png").exists()


def test_size_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(session_bundle, "MAX_BYTES", 10)
    bundle = _bundle(
        tmp_path / "big.dcsession",
        _manifest(original="x.png"),
        {"original/x.png": b"0" * 100},
    )
    with pytest.raises(SessionError, match="larger"):
        load_session(bundle, tmp_path / "restored")


def test_missing_media_file_is_rejected(tmp_path):
    bundle = _bundle(tmp_path / "m.dcsession", _manifest(is_media=True, media_type="audio"))
    with pytest.raises(SessionError, match="media"):
        load_session(bundle, tmp_path / "restored")
