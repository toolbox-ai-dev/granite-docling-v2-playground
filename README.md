# Granite Docling V2 Playground

![Teaser](assets/images/2026-12-11_13-54-20.gif)

Drop a page, get [DocLang](https://doclang.ai/viewer/). This app runs the Granite-Docling v2 checkpoints ([500M](https://huggingface.co/ibm-granite/granite-docling-v2-500m) and [2B](https://huggingface.co/ibm-granite/granite-docling-v2-2b)) inside the [DocLang viewer](https://github.com/doclang-project/viewer), locally on your machine.

- **Documents and images** (PNG, JPG, PDF) are converted page by page, with the DocLang output streaming live into the viewer.
- **Audio and video** (WAV, MP3, M4A, AAC, OGG, FLAC, MP4, AVI, MOV, WEBM, MKV) are transcribed with Whisper. The transcript is synchronized with the player.
- **YouTube links** are downloaded and transcribed the same way.
- **Export** the result as DCLX, JSON, HTML or Markdown, or send it to [OpenRAG](#openrag-integration).
- **Save and restore** a conversion as one `.dcsession` file ([Sessions](#sessions)).

This repository is the **playground** (`src/app.py`), not the full workbench demo.

## Contents

- [Quick start](#quick-start)
- [Prerequisites](#prerequisites)
- [Usage](#usage)
- [Choosing a checkpoint](#choosing-a-checkpoint)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [Project layout](#project-layout)
- [License](#license)
- [Credits](#credits)

## Quick start

```bash
# 1. Install uv (once). See https://docs.astral.sh/uv/ for other platforms.
brew install uv

# 2. Get the code
git clone https://github.com/toolbox-ai-dev/granite-docling-v2-playground.git
cd granite-docling-v2-playground

# 3. Run. The first run creates .venv, installs everything and downloads the models.
uv run src/app.py
```

Then open the address Gradio prints, normally **<http://127.0.0.1:7860>**, and drop a file on the viewer.

> [!IMPORTANT]
> Open `127.0.0.1` or `localhost`, **not** `http://0.0.0.0:7860`. Browsers treat `0.0.0.0` as an insecure origin,
> and the viewer needs `crypto.randomUUID`, so it would stay on its start screen.

> [!NOTE]
> The first start is slow: Python packages, the Granite-Docling checkpoint and the DocLang viewer are downloaded
> once and cached. Later starts are fast.

**Not on Apple silicon** (Linux, Windows, Intel Mac), or you want PyTorch only? Use:

```bash
uv run --no-group mlx src/app.py
```

On machines without Apple silicon, uv skips the MLX group on its own, so plain `uv run src/app.py` works there too.

## Prerequisites

| Requirement | Needed for | Notes |
| --- | --- | --- |
| **[uv](https://docs.astral.sh/uv/)** | Everything | Installs **Python 3.13+** (`requires-python` in `pyproject.toml`) and all packages on the first `uv run`. Nothing else has to be installed by hand. |
| **Internet access** (first run) | Everything | Downloads the Granite-Docling checkpoint (Hugging Face), the DocLang viewer (GitHub) and, on the first audio/video transcription, the Whisper `base` model. All are cached afterwards. |
| **[ffmpeg](https://ffmpeg.org/)** | YouTube videos as full video only | `brew install ffmpeg` (macOS) or `apt install ffmpeg` (Debian/Ubuntu). It merges YouTube's separate video and audio streams. Without it a YouTube link downloads a single file, which may be audio only. Dropped files and documents do not need it. |
| **Apple silicon** | Optional | Enables the faster MLX checkpoints. Other machines use the PyTorch checkpoints. |

## Usage

1. Start the app (see [Quick start](#quick-start)) and open it in your browser.
2. Drop a document, image, audio or video file on the viewer, or paste a single YouTube URL into the box in the header and press **Enter** or *Transcribe* (playlists are refused).
3. Watch the conversion stream in. Use **Stop** to cancel it.
4. Edit the result if you like (see [Editing](#editing)).
5. Use **Download** to save the result as DCLX, JSON, HTML or Markdown. **← Back** returns to the viewer's start screen.

### Editing

Once a conversion is finished, the DocLang pane of the viewer is editable: switch it to the Raw source and type, or use the
visual inspector (select an element, change its text, drag boxes, add or remove elements). The Raw source is laid out as the
Visual tab is (an element's head, list items and cells on lines of their own, indented) and shown in colour (tags,
attributes, text, CDATA). Undo, redo and *Discard* work as in the viewer. Every
edit goes back to the app, so **Download** (DCLX, JSON, HTML, Markdown) and *Upload to OpenRAG* carry your changes, not the
model's output. *Save* does not write a file: it keeps the current state in memory, and *Discard* goes back to it (to the
model's output until something is saved).

- A conversion that is still running cannot be edited. Audio and video transcripts are not editable.
- Page images do not change. If you add or remove `<page_break/>` elements, the document keeps its number of pages: pages
  left over join the last one, missing ones are empty.
- Starting a new conversion drops the edits.
- *Read from page* (OCR in the browser) is switched off: it downloads a 1.2 GB model, and the app already has one.

### Documents and images

Pages are converted one by one and streamed as DocLang. PDFs are rasterized with `docling-parse`, limited to **10 pages** by
default. Change this with `MAX_PAGES=N`, or `MAX_PAGES=0` for no limit.

### Audio and video

Media is transcribed with Whisper including timestamps. The player is shown on the left and the interactive transcript in
the Preview pane. While playing or scrubbing, the transcript highlights and scrolls along, and clicking a timestamp seeks
the playback right away.

### Toolbar

- The model name, **Download** (once something is converted) and **Stop** (while converting).
- **Advanced** opens a row showing the document and its progress (then the time it took). It lets you re-run the
  conversion with another prompt (default `<doclang>`) or checkpoint, using **Convert**. It stays open or closed as you left
  it in this browser. `?advanced=on` in the URL opens it from the start.
- **Reset all** closes the document, resets the prompt and checkpoint, closes Advanced and clears the viewer's saved settings.

## Choosing a checkpoint

| Checkpoint | Platform | Notes |
| --- | --- | --- |
| `ibm-granite/granite-docling-v2-2b` | Any | Reference checkpoint and the default when `MODEL_ID` is not set. |
| `ibm-granite/granite-docling-v2-500m` | Any | Smaller and lighter. |
| `ibm-granite/granite-docling-v2-2b-mlx` | Apple silicon | 8-bit MLX through [mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm), no PyTorch in generation. |
| `ibm-granite/granite-docling-v2-500m-mlx` | Apple silicon | 8-bit MLX, fastest option. |

Pick one in the **Advanced** row, or start with one by setting `MODEL_ID`:

```bash
MODEL_ID=ibm-granite/granite-docling-v2-500m-mlx uv run src/app.py
```

MLX and PyTorch checkpoints must match the installed runtime: the "(MLX)" entries only appear in the dropdown when `mlx-vlm`
is importable. On machines without it, set `MODEL_ID` to a PyTorch checkpoint such as `ibm-granite/granite-docling-v2-500m`.

### Apple silicon (MLX)

`mlx-vlm` is in the `mlx` dependency group, which uv installs by default. If your shell has another virtualenv active, run
`deactivate` first, or uv warns that `VIRTUAL_ENV` is ignored.

The 2B (MLX) also decodes **speculatively**, using the multi-token-prediction heads of the original
[2B checkpoint](https://huggingface.co/ibm-granite/granite-docling-v2-2b) as drafter. Measured here this is about 1.15x faster
(not the 1.9x of the model card). The 500M got slower with it, so it runs without. The first conversion downloads the drafter
checkpoint (5 GB). Set `MLX_SPECULATIVE=0` to turn it off.

### Without MLX (PyTorch only)

To run only PyTorch checkpoints, also on a Mac:

```bash
uv sync --no-group mlx
uv run --no-group mlx src/app.py
```

`uv sync --no-group mlx` also removes `mlx-vlm` from an existing `.venv`. `uv run --no-group mlx` alone only skips installing
it, and a later plain `uv run src/app.py` puts it back.

## Configuration

The app runs without any configuration. To change settings, copy the sample file:

```bash
cp .env.sample .env
```

Settings are read from `.env` in the project root (git-ignored) or from environment variables, which win over `.env`:

```bash
MAX_PAGES=0 MODEL_ID=ibm-granite/granite-docling-v2-500m-mlx uv run src/app.py
```

> [!NOTE]
> `.env.sample` is tuned for an Apple silicon Mac: it selects an `-mlx` checkpoint and port `8642`. On other machines,
> change `MODEL_ID` to a PyTorch checkpoint, and open the port you set in `GRADIO_SERVER_PORT` (default without it: `7860`).

### Options

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_ID` | `ibm-granite/granite-docling-v2-2b` | Checkpoint the dropdown starts with. |
| `MAX_PAGES` | `10` | Pages converted per PDF. `0` means no limit. |
| `SESSION_MAX_MB` | `4096` | Largest [session](#sessions) that Restore opens, in MB. |
| `MAX_NEW_TOKENS` | `16384` (500M), `24576` (2B) | Generation budget per page. Overrides both defaults when set. |
| `MLX_SPECULATIVE` | `1` | `0` disables speculative decoding on the 2B (MLX). |
| `HF_TOKEN` | – | Hugging Face token, if your environment needs one to download checkpoints. |
| `GRADIO_SERVER_NAME` | `127.0.0.1` | Interface the app listens on. `0.0.0.0` exposes it on the network; reach it via `localhost` or HTTPS. |
| `GRADIO_SERVER_PORT` | `7860` | Port the app listens on. |
| `STREAM_INTERVAL` | `0.1` | Seconds between streamed updates to the viewer. |
| `WHISPER_DEVICE` | `auto` | Where Whisper transcription of audio and video runs. |
| `WHISPER_COMPUTE_TYPE` | `default` (`int8` on CPU) | How Whisper computes. |
| `YOUTUBE_DOWNLOAD_DIR` | `.cache/youtube_downloads` | Where pasted YouTube videos are downloaded. Relative paths are from the project root. |
| `VIEWER_PANES` | `original,markup,preview` | Panes the viewer shows. |
| `VIEWER_COMMIT` | pinned in `src/viewer_pin.py` | Try another commit of the viewer. |
| `VIEWER_URL` | – | Use another viewer that supports embedding (`?source=embed`), e.g. `http://localhost:8080/`. |
| `DEMO_SCRATCH_DIR` | `.cache/simple_demo` | Scratch directory for page images. |
| `NO_LLM` | – | Any value streams a fixture document with no model. For UI work. |
| `OPENRAG_URL`, `OPENRAG_API_KEY` | – | Enable the [OpenRAG upload](#openrag-integration). |

### The viewer

The embedded viewer is the [DocLang viewer](https://github.com/doclang-project/viewer) at a pinned commit
(`src/viewer_pin.py`), downloaded at start into `.cache/viewer/` and served with the app. If the download fails, the app
falls back to `https://doclang.ai/viewer/`.

### YouTube

Paste the URL of a single video into the header box. The video is downloaded with `yt-dlp` as MP4 (best MP4 video plus M4A
audio, merged with [`ffmpeg`](#prerequisites)) and then transcribed like a dropped media file. Without `ffmpeg` only a single
file can be downloaded: the MP4 if YouTube offers one with sound, otherwise just the audio.

### Sessions

**Download → Session** saves a finished conversion as `<name>.dcsession`, a zip with the uploaded file (Original), the page
images (Preview), the DocLang of every page (including your edits), the model's tokens, the transcript segments of audio
and video, and the checkpoint used. **Restore** (next to Download) opens one again. The viewer, **Download** and
*Upload to OpenRAG* then behave as after a conversion, because the DCLX, JSON, HTML and Markdown files are written again from
the restored pages. Restoring is refused while a conversion runs, and a bad file leaves the open document as it is.
`SESSION_MAX_MB` (default 4096) caps the size of a session that is opened.

### OpenRAG integration

When both `OPENRAG_URL` and `OPENRAG_API_KEY` are set, an *Upload to OpenRAG* button appears next to Download and ingests the
converted Markdown into that OpenRAG instance. Without them there is no button.

- `OPENRAG_URL` is the API base **without** `/v1`. With the default OpenRAG Docker setup it is `http://localhost:3000/api`
  (the frontend proxies the backend there).
- Create the key in OpenRAG's settings. It needs the `knowledge:upload` permission.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| The viewer never leaves its start screen. | Open `http://127.0.0.1:<port>` or `http://localhost:<port>`, not `0.0.0.0`. |
| uv warns that `VIRTUAL_ENV` is ignored. | Run `deactivate` first. |
| The "(MLX)" checkpoints are missing from the dropdown. | `mlx-vlm` is not installed. This is expected without Apple silicon or with `--no-group mlx`. |
| Startup fails with an MLX `MODEL_ID` on Linux, Windows or Intel Mac. | Set `MODEL_ID` to a PyTorch checkpoint, e.g. `ibm-granite/granite-docling-v2-500m`. This is the usual cause when you copied `.env.sample` unchanged. |
| A PDF stops after 10 pages. | This is the default limit. Set `MAX_PAGES=0` (or another number). |
| A YouTube download contains only audio. | Install `ffmpeg` so video and audio streams can be merged. |
| The first conversion takes minutes. | Models are being downloaded. This happens once. |
| The viewer download fails. | The app falls back to `https://doclang.ai/viewer/`. Check your network and GitHub access. |

## Development

```bash
# Run the test suite with coverage
uv run pytest --cov=src

# Run one test file or one test
uv run pytest tests/test_app.py -v
uv run pytest tests/test_app.py -k test_on_convert -v

# Lint (and auto-fix)
uv run ruff check src tests
uv run ruff check --fix src tests

# Scan dependencies for known vulnerabilities
uv run pip-audit
```

For UI work without loading a model, start the app with `NO_LLM=1 uv run src/app.py`.

### Pre-commit checks

`.pre-commit-config.yaml` runs ruff, pytest and detect-secrets (baseline in `.secrets.baseline`). Run them by hand with:

```bash
uv run pre-commit run --all-files
```

Refresh the secrets baseline after reviewing new findings:

```bash
uv run detect-secrets scan --exclude-files '^uv\.lock$' > .secrets.baseline
```

To run the checks on every commit, enable the repo hook once:

```bash
git config --local core.hooksPath .githooks
```

The hook runs the checks and then the global pre-commit hook (e.g. a company-wide secrets scanner). The other hooks
(`commit-msg`, `pre-push`, …) are symlinks to `.githooks/forward`, which passes them on to the global ones, so those stay
active. Plain `pre-commit install` refuses to run when `core.hooksPath` is set globally.

## Project layout

```text
src/
  app.py               Gradio app, model loading and conversion handlers
  app.css, app_head.html  Carbon-style theme and the bridge to the embedded viewer
  ui.py                Streaming helpers (repairs partial DocLang tags in flight)
  viewer_pin.py        Downloads the pinned DocLang viewer into .cache/viewer/
  pdf_pages.py         PDF rasterization with docling-parse
  media_transcribe.py  Whisper transcription and the synchronized player
  youtube_download.py  YouTube download via yt-dlp
  doc_export.py        DCLX, JSON, HTML and Markdown export
  openrag_upload.py    Optional OpenRAG upload
  session_bundle.py    Save and restore a conversion as a .dcsession zip
tests/                 pytest suite
data/                  Fixture document used by NO_LLM
```

Dependency versions are declared in `pyproject.toml` and locked in `uv.lock`. `transformers` is required because it is the
first release line with `granite_docling` support.

## License

Apache-2.0, as declared in `pyproject.toml`. The Granite-Docling checkpoints are governed by their own licenses on Hugging Face
([500M](https://huggingface.co/ibm-granite/granite-docling-v2-500m), [2B](https://huggingface.co/ibm-granite/granite-docling-v2-2b)).

## Credits

This project is based on the original
[Granite Docling v2 Playground](https://huggingface.co/spaces/ibm-granite/granite-docling-v2-playground) Space by IBM Granite on
Hugging Face. Thanks to the IBM Granite team for the playground and the Granite-Docling models.
