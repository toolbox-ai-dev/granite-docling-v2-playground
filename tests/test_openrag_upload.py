"""Unit tests for src/openrag_upload.py."""

from __future__ import annotations

import httpx
import pytest

import openrag_upload
from openrag_upload import OpenRAGError, upload_markdown


def test_configured(monkeypatch):
    monkeypatch.setenv("OPENRAG_URL", "")
    monkeypatch.setenv("OPENRAG_API_KEY", "")
    assert not openrag_upload.openrag_configured()
    monkeypatch.setenv("OPENRAG_URL", "http://rag:9")
    assert not openrag_upload.openrag_configured()
    monkeypatch.setenv("OPENRAG_API_KEY", "orag_x")
    assert openrag_upload.openrag_configured()


def test_requires_config(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENRAG_URL", "")
    monkeypatch.setenv("OPENRAG_API_KEY", "")
    with pytest.raises(OpenRAGError, match="OPENRAG_URL"):
        upload_markdown(tmp_path / "a.md")


def test_upload_posts_file(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENRAG_API_KEY", "orag_x")
    monkeypatch.setenv("OPENRAG_URL", "http://rag:9/")
    md = tmp_path / "a.md"
    md.write_text("# Hi")
    seen = {}

    def fake_post(url, **kwargs):
        seen.update(url=url, **kwargs)
        return httpx.Response(202, json={"task_id": "t1"})

    monkeypatch.setattr(openrag_upload.httpx, "post", fake_post)
    assert upload_markdown(md) == "t1"
    assert seen["url"] == "http://rag:9/v1/documents/ingest"
    assert seen["headers"] == {"X-API-Key": "orag_x"}
    assert seen["files"]["file"][0] == "a.md"


def test_upload_errors(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENRAG_API_KEY", "orag_x")
    monkeypatch.setenv("OPENRAG_URL", "http://rag:9")
    md = tmp_path / "a.md"
    md.write_text("x")
    monkeypatch.setattr(openrag_upload.httpx, "post", lambda *a, **k: httpx.Response(401, text="no"))
    with pytest.raises(OpenRAGError, match="401"):
        upload_markdown(md)

    def boom(*a, **k):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(openrag_upload.httpx, "post", boom)
    with pytest.raises(OpenRAGError, match="not reachable"):
        upload_markdown(md)
