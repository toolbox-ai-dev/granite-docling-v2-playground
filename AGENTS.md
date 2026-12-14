# AGENTS.md

This file provides guidance to agents when working with code in this repository.

## Commands

```bash
# Run application (default MLX on Apple Silicon; auto-creates .venv)
uv run src/app.py

# Run application without MLX (PyTorch only)
uv run --no-group mlx src/app.py

# Run full test suite with coverage
uv run pytest --cov=src

# Run a single test file or specific test function
uv run pytest tests/test_app.py -v
uv run pytest tests/test_app.py -k test_on_convert -v

# Code style and linting (check & auto-fix)
uv run ruff check src tests
uv run ruff check --fix src tests

# Scan dependencies for known security vulnerabilities
uv run pip-audit
```

## Project Architecture & Critical Gotchas

- **Gradio CSS Scoping**: `gr.Blocks` ignores `elem_classes`. All Carbon Design System styling in `src/app.css` depends on the top-level `gr.Column(elem_classes=["vw-app", "vw-shell"])`.
- **Viewer iframe Bridge**: The DocLang viewer (`github.com/doclang-project/viewer`) is downloaded to `.cache/viewer/<commit>/` (`src/viewer_pin.py`). Gradio communicates with the iframe via HTML payload data attributes (`viewer_payload_html`) and `postMessage` (`doclang-viewer:*`) handled by `src/app_head.html`.
- **Live XML Streaming**: `stream_document(written)` in `src/ui.py` repairs partial XML / DocLang tags in flight so the viewer can safely parse streaming LLM output.
- **Dropzone Remounting**: Gradio's single file input turns into a static chip upon upload; `reset_dropzone()` returns `gr.update(value=None)` to allow subsequent drag-and-drop actions.
- **Media Transcription & Sync Player**: `src/media_transcribe.py` handles audio (WAV, MP3, M4A, AAC, OGG, FLAC) and video (MP4, AVI, MOV, WEBM, MKV) files using `faster-whisper` and `av`. Renders synchronized media player and timestamped transcript in `render_media_viewer_html()` with bi-directional scrubbing synchronization.
- **Origin Security**: The DocLang viewer requires `crypto.randomUUID()`. Always bind to and open `127.0.0.1:7860` (or `localhost`), not `0.0.0.0:7860` where browsers reject it as an insecure origin.
- **Export Pipeline**: `src/doc_export.py` generates DCLX (via `doclang.pack`), JSON (`DoclingDocument.save_as_json`), HTML, and Markdown for download.
- **Inline Editing**: The viewer only edits files it opened, not documents the host `show`s. `src/viewer_edit.js` (appended to `config.js` by `src/viewer_pin.py`) overrides the viewer's `editableEntry`, `commitMarkupText` and `applyLiveDocument` by name, so it is tied to `VIEWER_COMMIT`: re-check those names when the commit moves (it logs a console warning and does nothing if one is gone). Edits travel viewer → `doclang-viewer:edited` → `src/app_head.html` → hidden `.vw-edit-box` textbox → `on_edit` (`src/app.py`), which splits the markup back into pages with `split_markup` and re-runs `on_export`. `on_edit` deliberately does not re-render the viewer payload, which would re-`show` the document. Save is in-memory only (it resets the entry's dirty state; it never downloads). The Raw view's colours come from `viewer_edit.js` replacing the viewer's `appendEditorBackdropText` (the textarea's own text is transparent, the backdrop behind it is coloured): it must keep the viewer's cuts for the current line, element and caret. `format_markup` (`src/doc_export.py`) lays the markup out like the Visual tab (heads, list items and cells on their own lines, indented) in `document_markup` (`src/app.py`); it only adds whitespace DocLang ignores, never inside a block's own text, where a line break reads as a space (tests compare the converted document before and after).
- **Sessions**: `src/session_bundle.py` saves/restores a conversion as a `.dcsession` zip (`manifest.json`, `original/<file>`, `pages/page-NNN.png`). `on_upload` copies the uploaded file to `<scratch>/original/` (media stays where it was copied) and records it in `state["original"]`; `_convert` records `state["model"]`. `on_export` adds the session to the Download menu, and `on_restore` (the Restore `gr.UploadButton`) rebuilds `doc_state` with `complete=True` in a new scratch dir, then the usual `on_export` chain runs, so Download and OpenRAG work on it unchanged. Never store derived exports in the bundle; they are regenerated. Restore reads only named members through a byte budget (`SESSION_MAX_MB`), never `extractall`.
