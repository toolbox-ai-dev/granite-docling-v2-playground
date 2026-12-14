"""The embedded DocLang viewer: a pinned commit of github.com/doclang-project/viewer.

The app downloads that commit once, at start, into a cache folder and serves it itself, so the Space runs the viewer
it was tested with, whatever doclang.ai serves. To move to another viewer, change `VIEWER_COMMIT` (a full commit id
that stays on GitHub: on `main`, or tagged). Left out of the download: what the playground doesn't use (the viewer's
own samples and demo data, docs, scripts); `config.js` is the playground's own, with `viewer_edit.js` appended: it
makes a finished conversion editable in the viewer (that script says how, and what to check when the commit moves).
"""

from __future__ import annotations

import re
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

VIEWER_REPO = "doclang-project/viewer"
VIEWER_COMMIT = "e1701d1e4d23451ca182fb361012f0c8dc4381e3"

_SKIP = re.compile(
    r"^((demo_data|scripts|assets/samples)(/|$)|assets/viewer\.png$|assets/[^/]*\.dclx$|README\.md$|API\.md$"
    r"|\.gitignore$|config\.js$)"
)
_EDIT_JS = (Path(__file__).parent / "viewer_edit.js").read_text(encoding="utf-8")
# The playground's deployment of the viewer (see the viewer's API.md): no stream demo, which is for working on it, and
# no "Read from page" (`editing.ocr`), which downloads a 1.2 GB model into the browser: the playground has its own.
# Injects Carbon Design System styles into the viewer iframe (crisp 0px corners, Carbon primary buttons, IBM Plex fonts).
_CONFIG_JS = """window.DOCLANG_CONFIG = { features: { "streaming.demo": "never", "editing.ocr": "never" } };
(() => {
  // The playground is dark only. Saving the choice lets the viewer's own pre-paint script pick dark on the next load,
  // so a refresh doesn't flash its light default before the host's `configure` message arrives.
  try { localStorage.setItem("doclang-viewer-theme", "dark"); } catch { /* storage not accessible */ }
  document.documentElement.dataset.theme = "dark";
  const style = document.createElement("style");
  style.textContent = `
    *, *::before, *::after {
      --font-ui: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
      --font-mono: "IBM Plex Mono", "Menlo", "DejaVu Sans Mono", monospace !important;
    }
    button, .empty-state-btn, .page-nav-btn, .header-btn, .tool-btn, .view-toggle, .tab-btn, .btn, input, select, textarea {
      border-radius: 0 !important;
    }
    .empty-state-btn {
      border-radius: 0 !important;
      font-family: var(--font-ui) !important;
      font-size: 0.875rem !important;
      font-weight: 400 !important;
      transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease !important;
    }
    .empty-state-btn.is-primary {
      background: #0f62fe !important;
      border-color: #0f62fe !important;
      color: #ffffff !important;
      font-weight: 500 !important;
    }
    .empty-state-btn.is-primary:hover {
      background: #0353e9 !important;
      border-color: #0353e9 !important;
    }
    .empty-state-btn:not(.is-primary) {
      background: #161616 !important;
      border-color: #6f6f6f !important;
      color: #f4f4f4 !important;
    }
    .empty-state-btn:not(.is-primary):hover {
      background: #262626 !important;
      border-color: #8d8d8d !important;
    }
  `;
  document.head.appendChild(style);
})();
""" + _EDIT_JS


def prepare_viewer(cache_root: Path, commit: str = VIEWER_COMMIT) -> Path | None:
    """The viewer at `commit`, downloaded into `cache_root` unless it is there already; None if it can't be had."""
    dest = cache_root / commit
    if (dest / "index.html").is_file():
        (dest / "config.js").write_text(_CONFIG_JS, encoding="utf-8")
        print(f"[viewer] {VIEWER_REPO}@{commit} (cached)", flush=True)
        return dest
    cache_root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=cache_root, prefix=".download-"))
    url = f"https://codeload.github.com/{VIEWER_REPO}/tar.gz/{commit}"
    try:
        with urllib.request.urlopen(url, timeout=60) as response, tarfile.open(fileobj=response, mode="r|gz") as tar:
            for member in tar:
                # The archive's files are under one top folder (`viewer-<commit>/`).
                _, _, path = member.name.partition("/")
                if not path or _SKIP.match(path):
                    continue
                member.name = path
                tar.extract(member, tmp, filter="data")
        if not (tmp / "index.html").is_file():
            raise RuntimeError("no index.html in the download")
        (tmp / "config.js").write_text(_CONFIG_JS, encoding="utf-8")
        (tmp / "VERSION").write_text(commit + "\n", encoding="utf-8")
        tmp.rename(dest)
        print(f"[viewer] {VIEWER_REPO}@{commit} (downloaded)", flush=True)
        return dest
    except Exception as err:  # noqa: BLE001 — any failure: the app falls back to another viewer
        shutil.rmtree(tmp, ignore_errors=True)
        if (dest / "index.html").is_file():  # another process got there first
            print(f"[viewer] {VIEWER_REPO}@{commit} (cached)", flush=True)
            return dest
        print(f"[viewer] could not download {VIEWER_REPO}@{commit}: {err}", flush=True)
        return None
