"""Save a converted document as one file, and open it again.

A ``.dcsession`` is a zip: ``manifest.json`` (the DocLang of every page, the model's tokens, the transcript segments,
the model that converted it), the page images the viewer shows as Original and Preview, and the uploaded file itself.
Nothing derived is stored: Download and OpenRAG write their files from the restored pages like after a conversion.

A bundle may come from anyone, so it is never extracted wholesale. Only the members this module names are read, one
by one, to paths it builds itself, and the total size is capped (``SESSION_MAX_MB``, default 4096).
"""

from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

from pdf_pages import UPLOAD_SUFFIXES

SESSION_SUFFIX = ".dcsession"
FORMAT = "granite-docling-session"
VERSION = 1
MAX_BYTES = int(os.environ.get("SESSION_MAX_MB", "4096")) * 1024 * 1024
MAX_PAGES_IN_BUNDLE = 100_000

_MANIFEST = "manifest.json"


class SessionError(RuntimeError):
    """A bundle that cannot be written or opened; the message says why."""


def _original_name(original: str) -> str:
    """The file name the uploaded file is kept under, or ``""`` when there is none to keep."""
    return Path(original).name if original and Path(original).is_file() else ""


def save_session(state: dict, out_dir: str | Path, *, name: str = "document") -> Path:
    """Write the converted document in ``state`` as ``out_dir/<name>.dcsession`` and return it."""
    pages = state.get("pages") or []
    if not pages:
        raise SessionError("Convert a document before saving it.")

    is_media = bool(state.get("is_media"))
    original = _original_name(state.get("original", ""))
    entries = []
    members: list[tuple[Path, str]] = []
    if original:
        members.append((Path(state["original"]), f"original/{original}"))
    for index, page in enumerate(pages, start=1):
        path = Path(page.get("path") or "")
        has_image = not is_media and path.is_file()
        if has_image:
            members.append((path, f"pages/page-{index:03d}.png"))
        entries.append(
            {
                "page_no": page.get("page_no", index),
                "doclang": page.get("doclang", ""),
                "written": page.get("written"),
                "tokens": page.get("tokens", []),
                "image": has_image,
            }
        )

    manifest = {
        "format": FORMAT,
        "version": VERSION,
        "source": state.get("source", ""),
        "model": state.get("model", ""),
        "total": state.get("total", len(pages)),
        "is_media": is_media,
        "media_type": state.get("media_type", ""),
        "segments": state.get("segments", []),
        "original": original,
        "pages": entries,
    }

    target = Path(out_dir) / f"{name}{SESSION_SUFFIX}"
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr(_MANIFEST, json.dumps(manifest, ensure_ascii=False), compress_type=zipfile.ZIP_DEFLATED)
        for path, member in members:
            # Images and media are compressed already.
            archive.write(path, member, compress_type=zipfile.ZIP_STORED)
    return target


class _Budget:
    """What may still be written: the sizes a zip declares can be false, so the bytes actually written are counted."""

    def __init__(self, limit: int) -> None:
        self.left = limit

    def copy(self, archive: zipfile.ZipFile, member: str, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as src, dest.open("wb") as out:
            while chunk := src.read(1024 * 1024):
                self.left -= len(chunk)
                if self.left < 0:
                    raise SessionError(f"The session is larger than {MAX_BYTES // (1024 * 1024)} MB.")
                out.write(chunk)


def _manifest(archive: zipfile.ZipFile) -> dict:
    if sum(info.file_size for info in archive.infolist()) > MAX_BYTES:
        raise SessionError(f"The session is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    try:
        manifest = json.loads(archive.read(_MANIFEST))
    except (KeyError, ValueError) as exc:
        raise SessionError("Not a session file: its manifest is missing or unreadable.") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise SessionError("Not a session file.")
    if manifest.get("version") != VERSION:
        raise SessionError(f"Unsupported session version {manifest.get('version')!r}.")
    pages = manifest.get("pages")
    if not isinstance(pages, list) or not pages or len(pages) > MAX_PAGES_IN_BUNDLE:
        raise SessionError("The session has no pages.")
    return manifest


def load_session(path: str | Path, scratch: str | Path) -> dict:
    """Open a bundle into ``scratch`` and return the state of a document converted just now (as ``empty_state`` plus)."""
    scratch = Path(scratch)
    try:
        with zipfile.ZipFile(path) as archive:
            return _load(archive, scratch)
    except (zipfile.BadZipFile, OSError, KeyError) as exc:
        raise SessionError(f"The session file cannot be read: {exc}") from exc


def _load(archive: zipfile.ZipFile, scratch: Path) -> dict:
    manifest = _manifest(archive)
    budget = _Budget(MAX_BYTES)
    is_media = bool(manifest.get("is_media"))

    original = ""
    name = Path(str(manifest.get("original") or "")).name
    if name:
        if Path(name).suffix.lower() not in UPLOAD_SUFFIXES:
            raise SessionError(f"The session holds an unsupported file: {name}.")
        # A media file is what the player and the transcription read, so it sits where the page would.
        dest = scratch / name if is_media else scratch / "original" / name
        budget.copy(archive, f"original/{name}", dest)
        original = str(dest)

    pages = []
    for index, entry in enumerate(manifest["pages"], start=1):
        if not isinstance(entry, dict):
            raise SessionError("The session's pages are malformed.")
        image = ""
        if entry.get("image") and not is_media:
            dest = scratch / f"page-{index:03d}.png"
            budget.copy(archive, f"pages/page-{index:03d}.png", dest)
            image = str(dest)
        elif is_media:
            image = original
        pages.append(
            {
                "page_no": entry.get("page_no", index),
                "path": image,
                "doclang": entry.get("doclang") or "",
                "written": entry.get("written"),
                "tokens": entry.get("tokens") or [],
            }
        )

    state = {
        "pages": pages,
        "total": manifest.get("total", len(pages)),
        "source": str(manifest.get("source") or ""),
        "scratch": str(scratch),
        "original": original,
        "model": str(manifest.get("model") or ""),
        "complete": True,
        "is_media": is_media,
        "media_type": str(manifest.get("media_type") or ""),
        "media_url": "",
        "segments": manifest.get("segments") or [],
    }
    if is_media:
        if not original:
            raise SessionError("The session's media file is missing.")
        state["media_url"] = f"/gradio_api/file={original}"
        pages[0]["is_media"] = True
        pages[0]["media_url"] = state["media_url"]
    return state
