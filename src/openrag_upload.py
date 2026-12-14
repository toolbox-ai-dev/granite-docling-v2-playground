"""Send a converted document, as Markdown, to an OpenRAG knowledge base.

``POST {OPENRAG_URL}/v1/documents/ingest`` takes a multipart ``file`` and an ``X-API-Key`` header. OpenRAG
answers with a task that ingests the file in the background; the task is not waited for.
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx

TIMEOUT = 60.0


class OpenRAGError(RuntimeError):
    """The upload cannot be made or was refused; the message says why."""


def openrag_url() -> str:
    return (os.environ.get("OPENRAG_URL") or "").strip().rstrip("/")


def openrag_configured() -> bool:
    """Both ``OPENRAG_URL`` and ``OPENRAG_API_KEY`` are set; the upload button only shows then."""
    return bool(openrag_url() and (os.environ.get("OPENRAG_API_KEY") or "").strip())


def upload_markdown(path: str | Path) -> str:
    """Ingest the Markdown file into OpenRAG and return the task id (or ``""`` if OpenRAG gave none)."""
    if not openrag_configured():
        raise OpenRAGError("Set OPENRAG_URL and OPENRAG_API_KEY in .env to upload to OpenRAG.")
    api_key = os.environ["OPENRAG_API_KEY"].strip()

    path = Path(path)
    url = f"{openrag_url()}/v1/documents/ingest"
    try:
        response = httpx.post(
            url,
            headers={"X-API-Key": api_key},
            files={"file": (path.name, path.read_bytes(), "text/markdown")},
            timeout=TIMEOUT,
        )
    except httpx.HTTPError as exc:
        raise OpenRAGError(f"OpenRAG is not reachable at {openrag_url()}: {exc}") from exc

    if response.status_code >= 400:
        raise OpenRAGError(f"OpenRAG refused the upload (HTTP {response.status_code}): {response.text[:200]}")
    try:
        return str(response.json().get("task_id") or "")
    except ValueError:
        return ""
