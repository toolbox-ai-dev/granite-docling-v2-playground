"""Granite-Docling v2 — playground.

The page, its DocLang and the preview are drawn by the DocLang viewer, embedded
below one toolbar: the prompt (default ``<doclang>``), the checkpoint, Convert
(Stop while converting) and Download. A PNG, JPG or PDF dropped on the viewer comes back here, is
converted page by page, and streams into the viewer as it is generated. The
prompt and the checkpoint sit in Advanced, a row under the toolbar (open from
the start with `?advanced=on`).
"""

from __future__ import annotations

import html
import importlib.util
import json
import os
import re
import shutil
import tempfile
import time
import traceback
from pathlib import Path
from queue import Queue
from threading import Thread

import gradio as gr
import torch
from dotenv import load_dotenv
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.generation.stopping_criteria import (
    StoppingCriteria,
    StoppingCriteriaList,
)
from transformers.generation.streamers import BaseStreamer

# Settings from the project's `.env` (MODEL_ID, MAX_PAGES, GRADIO_SERVER_NAME, ...). Before the imports below, which
# read some at import time. Variables already in the environment win; on the Space there is no `.env`.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from doc_export import (  # noqa: E402
    EXPORT_CHOICES,
    ExportError,
    converted_pages,
    export_document,
    export_stem,
    format_markup,
    split_markup,
)
from doc_export import (  # noqa: E402
    document_markup as complete_markup,
)
from media_transcribe import (  # noqa: E402
    is_media,
    is_video,
    render_media_viewer_html,
    transcribe_media_stream,
)
from openrag_upload import OpenRAGError, openrag_configured, upload_markdown  # noqa: E402
from pdf_pages import (  # noqa: E402
    MAX_PAGES,
    UPLOAD_SUFFIXES,
    UnsupportedDocument,
    document_pages,
    is_pdf,
    page_total,
)
from session_bundle import SESSION_SUFFIX, SessionError, load_session, save_session  # noqa: E402
from themes.research_monochrome import theme  # noqa: E402
from ui import (  # noqa: E402
    DOCLANG_TASKS,
    doc_label_html,
    normalize_doclang_prompt,
    status_html,
    stream_document,
    tag_palette_html,
)
from viewer_pin import VIEWER_COMMIT, prepare_viewer  # noqa: E402
from youtube_download import YouTubeError, download_youtube, parse_video_url  # noqa: E402

APP_ROOT = Path(__file__).resolve().parent.parent
TITLE = "Granite Docling V2 Playground"
MODEL_CARD_URL = "https://huggingface.co/ibm-granite/granite-docling-v2-2b"
DEFAULT_PROMPT = "<doclang>"
# Per-checkpoint generate budget. `MAX_NEW_TOKENS` still overrides both when set.
MAX_NEW_TOKENS_BY_MODEL: dict[str, int] = {
    "ibm-granite/granite-docling-v2-500m": 16384,
    "ibm-granite/granite-docling-v2-2b": 24576,
}
DEFAULT_MAX_NEW_TOKENS = 16384
GPU_DURATION = int(os.environ.get("GPU_DURATION", "180"))
MODEL_CHOICES: list[tuple[str, str]] = [
    ("Granite Docling V2 500M", "ibm-granite/granite-docling-v2-500m"),
    ("Granite Docling V2 2B", "ibm-granite/granite-docling-v2-2b"),
]
# Where mlx-vlm is installed (Apple silicon, local runs), the MLX checkpoints too.
if importlib.util.find_spec("mlx_vlm") is not None:
    MODEL_CHOICES += [
        ("Granite Docling V2 500M (MLX)", "ibm-granite/granite-docling-v2-500m-mlx"),
        ("Granite Docling V2 2B (MLX)", "ibm-granite/granite-docling-v2-2b-mlx"),
    ]
# The 2B is the reference checkpoint, so a dropped file converts with it unless
# the dropdown says otherwise.
DEFAULT_MODEL_ID = os.environ.get("MODEL_ID", "ibm-granite/granite-docling-v2-2b")
if DEFAULT_MODEL_ID not in [model_id for _, model_id in MODEL_CHOICES]:
    MODEL_CHOICES.insert(0, (DEFAULT_MODEL_ID.rsplit("/", 1)[-1], DEFAULT_MODEL_ID))
FIXTURE_DOCLANG = (
    (APP_ROOT / "data" / "dummy_page_output.doclang")
    .read_text(encoding="utf-8")
    .strip()
)
SCRATCH_ROOT = Path(
    os.environ.get("DEMO_SCRATCH_DIR", APP_ROOT / ".cache" / "simple_demo")
)
# The DocLang viewer: by default the pinned commit (viewer_pin.py, `VIEWER_COMMIT` to try another), downloaded at
# start and served with the app; `VIEWER_URL` points at another that supports embedding (`?source=embed`), e.g. a
# local checkout. Should the download fail, the one on doclang.ai.
VIEWER_DIR = (
    None
    if os.environ.get("VIEWER_URL")
    else prepare_viewer(
        APP_ROOT / ".cache" / "viewer", os.environ.get("VIEWER_COMMIT") or VIEWER_COMMIT
    )
)
VIEWER_URL = os.environ.get("VIEWER_URL") or (
    f"/gradio_api/file={VIEWER_DIR / 'index.html'}"
    if VIEWER_DIR
    else "https://doclang.ai/viewer/"
)
if not VIEWER_DIR:  # the pinned one says so itself (viewer_pin.py)
    print(
        f"[viewer] {VIEWER_URL}"
        + ("" if os.environ.get("VIEWER_URL") else " (fallback)"),
        flush=True,
    )
VIEWER_PANES = os.environ.get("VIEWER_PANES", "original,markup,preview")
FAVICON_URL = "https://www.ibm.com/content/dam/adobe-cms/default-images/icon-512x512.png"
FAVICON = (
    f'<link rel="icon" type="image/png" sizes="512x512" href="{FAVICON_URL}">'
    f'<link rel="shortcut icon" href="{FAVICON_URL}">'
    f'<link rel="apple-touch-icon" href="{FAVICON_URL}">'
)
FONTS = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
    "family=IBM+Plex+Mono:ital,wght@0,400;0,500;0,600;1,400&"
    "family=IBM+Plex+Sans:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400;1,600&"
    'family=IBM+Plex+Serif:ital,wght@0,400;0,600;1,400&display=swap">'
)
HEAD = (
    FAVICON
    + FONTS
    + (Path(__file__).resolve().parent / "app_head.html").read_text(
        encoding="utf-8"
    )
)
try:
    import spaces

    gpu_task = spaces.GPU(duration=GPU_DURATION)
except ImportError:

    def gpu_task(fn):
        return fn


device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

# One checkpoint at a time: the 2B does not share a ZeroGPU slice with the 500M.
loaded: dict[str, tuple] = {}


def model_label(model_id: str) -> str:
    for label, choice in MODEL_CHOICES:
        if choice == model_id:
            return label
    return model_id


def max_new_tokens_for(model_id: str) -> int:
    """How many new tokens this checkpoint is allowed to emit."""
    override = os.environ.get("MAX_NEW_TOKENS")
    if override:
        return int(override)
    return MAX_NEW_TOKENS_BY_MODEL.get(
        model_id.removesuffix("-mlx"), DEFAULT_MAX_NEW_TOKENS
    )


def _hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def ensure_model_loaded(model_id: str) -> tuple:
    if model_id in loaded:
        return loaded[model_id]

    loaded.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    load_kwargs: dict = {}
    token = _hf_token()
    if token:
        load_kwargs["token"] = token
    processor = AutoProcessor.from_pretrained(model_id, **load_kwargs)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto" if torch.cuda.is_available() else None,
        **load_kwargs,
    )
    if not torch.cuda.is_available():
        model = model.to(device)
    loaded[model_id] = (processor, model)
    return loaded[model_id]


def clean_model_response(text: str) -> str:
    for token in (
        "<|end_of_text|>",
        "<|end|>",
        "<|assistant|>",
        "<|user|>",
        "<|system|>",
        "<pad>",
        "</s>",
        "<s>",
    ):
        text = text.replace(token, "")
    return text.strip()


class TokenDecoder:
    """Turns generated token ids into `[text, id, special]`, one per token.

    A token's text is what decoding it adds to the tokens before it: decoding a
    token alone loses the leading space some tokens carry, and a character
    split over several byte tokens only decodes once all of them are in. Those
    tokens come out as one, with the first one's id.
    """

    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        self.special = set(tokenizer.all_special_ids) | set(
            tokenizer.added_tokens_decoder
        )
        self.ids: list[int] = []
        self.prefix = 0  # decoding starts here, a few tokens back, for context
        self.read = 0  # tokens before this one have been handed over

    def add(self, token_ids: list[int]) -> list | None:
        self.ids.extend(token_ids)
        before = self.tokenizer.decode(
            self.ids[self.prefix : self.read], skip_special_tokens=False
        )
        after = self.tokenizer.decode(
            self.ids[self.prefix :], skip_special_tokens=False
        )
        if len(after) <= len(before) or after.endswith("\ufffd"):
            return None  # wait for the rest of a character
        first = self.ids[self.read]
        self.prefix, self.read = self.read, len(self.ids)
        return [after[len(before) :], first, first in self.special]


class TokenStreamer(BaseStreamer):
    """A `generate` streamer that yields each token from a `TokenDecoder`."""

    def __init__(self, tokenizer) -> None:
        self.decoder = TokenDecoder(tokenizer)
        self.queue: Queue = Queue()
        self.prompt_seen = False

    def put(self, value) -> None:
        if not self.prompt_seen:  # the first call carries the prompt
            self.prompt_seen = True
            return
        token = self.decoder.add(value.reshape(-1).tolist())
        if token is not None:
            self.queue.put(token)

    def end(self) -> None:
        self.queue.put(None)

    def __iter__(self):
        while (token := self.queue.get()) is not None:
            yield token


# How often the page is updated while a page converts. Every update sends the
# whole document again, so not at every token.
STREAM_INTERVAL = float(os.environ.get("STREAM_INTERVAL", "0.1"))


def _batched(tokens, answer: str = ""):
    """`(answer so far, new tokens)`, at most every `STREAM_INTERVAL` seconds."""
    batch: list[list] = []
    last = time.perf_counter()
    for token in tokens:
        answer += token[0]
        batch.append(token)
        if time.perf_counter() - last >= STREAM_INTERVAL:
            yield answer, batch
            batch = []
            last = time.perf_counter()
    yield answer, batch


# Sessions whose user pressed Stop: their conversion ends at the next token.
# Generation checks it as it goes (where it runs in this process: under
# ZeroGPU it does not, and stops once the page no longer reads from it).
_stop_requests: set[str] = set()


def _stop_requested(stop_key: str) -> bool:
    return bool(stop_key) and stop_key in _stop_requests


class _StopRequested(StoppingCriteria):
    """Ends `generate` once the session's Stop is pressed."""

    def __init__(self, stop_key: str) -> None:
        self.stop_key = stop_key

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return _stop_requested(self.stop_key)


def on_stop(request: gr.Request) -> None:
    if request is not None:
        _stop_requests.add(request.session_hash)


def _is_mlx(model_id: str) -> bool:
    return model_id.endswith("-mlx")


# Speculative decoding for MLX: the original checkpoint holds the multi-token-prediction heads that draft tokens for
# the 8-bit one (about 1.15x faster on the 2B; slower on the 500M, so it has none). It is an extra 5 GB download on
# first use. `MLX_SPECULATIVE=0` turns it off.
MLX_DRAFTERS = {
    "ibm-granite/granite-docling-v2-2b-mlx": "ibm-granite/granite-docling-v2-2b"
}


def _mlx_drafter(model_id: str):
    """`(draft_model, draft_kind)` for this MLX checkpoint, or None: not wanted, or not loadable."""
    source = MLX_DRAFTERS.get(model_id)
    if not source or os.environ.get("MLX_SPECULATIVE", "1") == "0":
        return None
    key = f"{model_id}#draft"
    if key not in loaded:
        from mlx_vlm.speculative.drafters import load_drafter

        try:
            loaded[key] = load_drafter(source)
        except Exception as exc:  # noqa: BLE001 - decoding without a drafter is only slower
            print(f"[mlx] no drafter for {model_id}: {exc!r}", flush=True)
            loaded[key] = None
    return loaded[key]


def generate_doclang_mlx(
    prompt: str, image_path: str, model_id: str, stop_key: str = ""
):
    """The same, with an MLX checkpoint through mlx-vlm (Apple silicon, local runs)."""
    from mlx_vlm import load, stream_generate
    from mlx_vlm.prompt_utils import apply_chat_template

    if model_id not in loaded:
        loaded.clear()
        loaded[model_id] = load(model_id)
    model, processor = loaded[model_id]
    drafter = _mlx_drafter(model_id)
    draft_kwargs = (
        {"draft_model": drafter[0], "draft_kind": drafter[1]} if drafter else {}
    )
    chat_prompt = apply_chat_template(processor, model.config, prompt, num_images=1)
    tokenizer = getattr(processor, "tokenizer", processor)
    decoder = TokenDecoder(tokenizer)

    def tokens():
        for result in stream_generate(
            model,
            processor,
            chat_prompt,
            image=[image_path],
            max_tokens=max_new_tokens_for(model_id),
            temperature=0.0,
            **draft_kwargs,
        ):
            if _stop_requested(stop_key):
                return
            if result.token is not None and (token := decoder.add([int(result.token)])):
                yield token

    yield from _batched(tokens())


_FIXTURE_TOKEN = re.compile(r"<[^>]*>|\s?[^\s<]+?(?=[\s<]|$)|\s+")


@gpu_task
def generate_doclang(
    prompt: str, image_path: str, model_id: str = DEFAULT_MODEL_ID, stop_key: str = ""
):
    """Yields `(answer so far, tokens added since the last yield)`.

    Only the new tokens travel with each step: under ZeroGPU every yield is
    pickled across processes.
    """
    if os.environ.get("NO_LLM"):
        # Tags as one token, words with their leading space: close enough to
        # exercise the token view without a model.
        pieces = _FIXTURE_TOKEN.findall(FIXTURE_DOCLANG)
        answer = ""
        for start in range(0, len(pieces), 40):
            if _stop_requested(stop_key):
                return
            time.sleep(0.04)
            batch = [
                [text, 1000 + start + i, text.startswith("<")]
                for i, text in enumerate(pieces[start : start + 40])
            ]
            answer += "".join(text for text, _, _ in batch)
            yield answer, batch
        return

    if _is_mlx(model_id):
        yield from generate_doclang_mlx(prompt, image_path, model_id, stop_key)
        return

    processor, model = ensure_model_loaded(model_id)
    image = Image.open(image_path).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": prompt}],
        }
    ]
    chat_prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(
        text=chat_prompt, images=[image], return_tensors="pt", fine_route=False
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    if getattr(model.model, "density_router", None) is not None:
        # Density router (500M), as in its model card: one vision-encoder pass decides whether the page is
        # dense enough to re-encode at 256 tokens per tile (fine) instead of 64 (coarse).
        with torch.no_grad():
            fine = bool(
                model.model.predict_fine_route(
                    inputs["pixel_values"].to(model.dtype),
                    inputs["pixel_attention_mask"],
                )[0]
            )
        print(f"density router: {'fine' if fine else 'coarse'} route", flush=True)
        if fine:
            inputs = processor(
                text=chat_prompt, images=[image], return_tensors="pt", fine_route=True
            )
            inputs = {key: value.to(device) for key, value in inputs.items()}
    streamer = TokenStreamer(processor.tokenizer)
    failure: list[BaseException] = []

    def run_generate() -> None:
        # A crash in this thread would otherwise leave the streamer open and
        # the page waiting on it until the GPU slot expires.
        try:
            model.generate(
                **inputs,
                streamer=streamer,
                max_new_tokens=max_new_tokens_for(model_id),
                do_sample=False,
                pad_token_id=processor.tokenizer.eos_token_id,
                stopping_criteria=StoppingCriteriaList([_StopRequested(stop_key)]),
            )
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller's side
            failure.append(exc)
            streamer.end()

    worker = Thread(target=run_generate)
    worker.start()
    for step in _batched(streamer):
        yield step
    if failure:
        raise failure[0]


def empty_state() -> dict:
    return {
        "pages": [],
        "total": 0,
        "source": "",
        "scratch": "",
        "status": "",
        "tone": "idle",
        # Every page converted: the viewer validates the document only then.
        "complete": False,
        "is_media": False,
        "media_type": "",
        "media_url": "",
        "segments": [],
        # The uploaded file as kept in the scratch dir, and the checkpoint that converted it: both go in a saved session.
        "original": "",
        "model": "",
    }


def _session_dir(previous: str = "") -> Path:
    if previous:
        shutil.rmtree(previous, ignore_errors=True)
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="doc-", dir=SCRATCH_ROOT))


def viewer_container_html(state: dict | None = None) -> str:
    """Return the interactive media viewer or standard DocLang iframe based on state."""
    if state and state.get("is_media"):
        return render_media_viewer_html(
            media_url=state.get("media_url", ""),
            is_video_file=state.get("media_type") == "video",
            segments=state.get("segments", []),
            complete=bool(state.get("complete")),
            media_filename=state.get("source", ""),
        )
    return viewer_frame_html()


def _frame(state: dict, *, status: str | None = None, tone: str = "idle") -> tuple:
    if status is None:
        status, tone = state.get("status", ""), state.get("tone", "idle")
    else:
        state = {**state, "status": status, "tone": tone}
    return (
        state,
        status_html(status, tone=tone),
        doc_label_html(state),
        viewer_payload_html(state),
        status_html(status, tone=tone) if tone == "error" else "",
        viewer_container_html(state),
    )


_DOCLANG_ROOT = re.compile(r"^\s*<doclang\b[^>]*>|</doclang>\s*$")


def document_markup(pages: list[dict], complete: bool = True) -> str:
    """One DocLang document for all pages, as far as each is converted.

    Until it is complete, it is the stream as the model writes it: the pages
    started so far, the last one cut off wherever the model is, and the root
    left open. The viewer closes what is open (its streaming mode).
    """
    if complete:
        # As in the DCLX download, a block to a line: that is what the Raw view shows (and edits).
        return format_markup(complete_markup(pages))
    started = [page for page in pages if page.get("written") is not None]
    bodies = [_DOCLANG_ROOT.sub("", page["written"]) for page in started]
    return "<doclang>" + "<page_break/>".join(bodies)


def viewer_payload_html(state: dict) -> str:
    """What the embedded viewer shows: the document's DocLang and page images.

    The script in the head watches this element and posts it to the viewer, so
    the iframe stays put while this re-renders on every update.
    """
    pages = state.get("pages") or []
    if not pages and not state.get("starting"):
        return '<div class="vw-viewer-payload" hidden></div>'
    images = [f"/gradio_api/file={page['path']}" for page in pages]
    # The model's own tokens, page after page; the viewer places them on the
    # markup (see `alignHostTokens` in the viewer).
    tokens = [token for page in pages for token in page.get("tokens", [])]
    return (
        '<div class="vw-viewer-payload" hidden'
        f' data-markup="{html.escape(document_markup(pages, bool(state.get("complete"))), quote=True)}"'
        f' data-images="{html.escape(json.dumps(images), quote=True)}"'
        f' data-tokens="{html.escape(json.dumps(tokens, ensure_ascii=False), quote=True)}"'
        f' data-complete="{"1" if state.get("complete") else ""}"'
        "></div>"
    )


def viewer_frame_html() -> str:
    query = f"source=embed&panes={VIEWER_PANES}&preview=paged&header=hide&editing=on"
    accept = json.dumps(sorted(UPLOAD_SUFFIXES))
    return (
        f'<iframe class="vw-viewer-frame" src="{html.escape(VIEWER_URL)}?{html.escape(query)}"'
        f' data-accept="{html.escape(accept, quote=True)}"'
        ' title="DocLang viewer"></iframe>'
    )


def on_upload(upload, previous: dict):
    previous = previous or empty_state()
    previous_scratch = previous.get("scratch", "")
    state = empty_state()
    if not upload:
        # Gradio unmounts the hidden upload after a single file. We reset it
        # after each load so the next file has somewhere to land; that reset
        # arrives here as an empty upload. Keep the document that is on screen.
        yield _frame(previous)
        return

    path = Path(upload)
    if is_media(path):
        scratch = _session_dir(previous_scratch)
        dest_media = scratch / path.name
        shutil.copy2(path, dest_media)
        media_url = f"/gradio_api/file={dest_media}"
        media_type = "video" if is_video(path) else "audio"
        state = {
            **state,
            "source": path.name,
            "scratch": str(scratch),
            "original": str(dest_media),
            "is_media": True,
            "media_type": media_type,
            "media_url": media_url,
            "segments": [],
            "total": 1,
            "pages": [
                {
                    "page_no": 1,
                    "path": str(dest_media),
                    "doclang": "",
                    "is_media": True,
                    "media_url": media_url,
                }
            ],
        }
        yield _frame(
            state,
            status=f"{'Video' if media_type == 'video' else 'Audio'} file ready — transcribing with timestamps…",
            tone="busy",
        )
        return

    pdf = is_pdf(path)
    if pdf:
        # A document on its way, before its first page is rendered: the viewer shows it being written, not the start screen.
        yield _frame(
            {**state, "starting": True},
            status=f"Converting {path.name} from PDF to page images with docling-parse…",
            tone="busy",
        )

    try:
        total = page_total(path)
        scratch = _session_dir(previous_scratch)
        original = scratch / "original" / path.name
        original.parent.mkdir()
        shutil.copy2(path, original)
        pages: list[dict] = []
        for page_no, image in document_pages(path, max_pages=MAX_PAGES):
            page_path = scratch / f"page-{page_no:03d}.png"
            image.save(page_path)
            pages.append({"page_no": page_no, "path": str(page_path), "doclang": ""})
            state = {
                **state,
                "pages": pages,
                "total": total,
                "source": path.name,
                "scratch": str(scratch),
                "original": str(original),
            }
            if pdf:
                yield _frame(
                    state,
                    status=f"PDF → image: rendered page {page_no} of {min(total, MAX_PAGES)}…",
                    tone="busy",
                )
    except (UnsupportedDocument, OSError, RuntimeError, ValueError) as exc:
        yield _frame(
            empty_state(), status=str(exc) or exc.__class__.__name__, tone="error"
        )
        return

    if not state["pages"]:
        yield _frame(
            empty_state(),
            status=f"No pages could be read from {path.name}.",
            tone="error",
        )
        return

    count = len(state["pages"])
    capped = f" (first {MAX_PAGES} of {total})" if total > count else ""
    yield _frame(
        state,
        status=f"{count} page{'s' if count != 1 else ''} ready{capped} — converting…",
        tone="busy",
    )


def on_youtube(url: str, previous: dict):
    """Download the YouTube video at `url` into the download folder, then open it like an uploaded media file.

    The transcription starts afterwards, chained in the event wiring as for a dropped file. A failure shows in the
    error bar and then raises, so the `.success()` chain behind this does not go on to convert the previous document.
    """
    previous = previous or empty_state()
    try:
        if not (url or "").strip():
            raise YouTubeError("Paste a YouTube video URL first.")
        parse_video_url(url)  # a bad URL fails at once, before "Downloading…"
        yield _frame(previous, status="Downloading YouTube video…", tone="busy")
        path = None
        for fraction, path in download_youtube(url):
            if path is None:
                percent = f" {fraction * 100:.0f}%" if fraction is not None else ""
                yield _frame(previous, status=f"Downloading YouTube video…{percent}", tone="busy")
    except YouTubeError as exc:
        yield _frame(previous, status=str(exc), tone="error")
        raise gr.Error(str(exc), print_exception=False) from exc
    yield from on_upload(str(path), previous)


def on_reset(request: gr.Request = None):
    """Reset all: as on_close, and the prompt and the checkpoint back to their defaults."""
    return (*on_close(request), DEFAULT_PROMPT, DEFAULT_MODEL_ID)


def on_close(request: gr.Request = None):
    """Back to the start screen: the conversion stops, the document goes (the viewer is told by the head script)."""
    key = request.session_hash if request is not None else ""
    if key in _converting:
        _closed.add(key)
        on_stop(request)
    return (*_frame(empty_state()), download_menu_html())


def reset_dropzone():
    """Put Gradio's File back in the empty-Upload state.

    After the first file, `file_count="single"` removes the file input and only
    leaves a file chip, so the next file the viewer hands over has nowhere to
    land. Clearing the value remounts it without touching the document (see the
    empty-upload branch of `on_upload`).
    """
    return gr.update(value=None)


# Sessions converting now, and those of them whose user went back to the start screen meanwhile.
_converting: set[str] = set()
_closed: set[str] = set()


def on_convert(
    prompt: str,
    state: dict,
    model_id: str = DEFAULT_MODEL_ID,
    request: gr.Request = None,
):
    stop_key = request.session_hash if request is not None else ""
    _converting.add(stop_key)
    try:
        for frame in _convert(prompt, state, model_id, stop_key):
            if stop_key in _closed:
                break
            yield frame
        if stop_key in _closed:
            # Its document is gone: the last word, after any update still on its way.
            yield _frame(empty_state())
    finally:
        _converting.discard(stop_key)
        _closed.discard(stop_key)
        _stop_requests.discard(
            stop_key
        )  # a Stop is for the conversion it was pressed in


def _convert(prompt: str, state: dict, model_id: str, stop_key: str):
    pages = state["pages"]
    if not pages:
        yield _frame(state, status="Drop a document first.", tone="error")
        return

    prompt = normalize_doclang_prompt(prompt or "") or DEFAULT_PROMPT
    model_id = model_id or DEFAULT_MODEL_ID
    started = time.perf_counter()
    state = {**state, "complete": False, "model": model_id}
    for page in pages:
        page["doclang"] = ""
        page["written"] = None  # what the model wrote so far, once the page is started
        page["tokens"] = []

    if state.get("is_media"):
        page = pages[0]
        media_path = page["path"]
        media_type = state.get("media_type", "media")
        yield _frame(
            state,
            status=f"Transcribing {media_type} with timestamps…",
            tone="busy",
        )
        started = time.perf_counter()
        try:
            for segments, doclang in transcribe_media_stream(media_path):
                if _stop_requested(stop_key):
                    break
                state = {**state, "segments": segments}
                page["doclang"] = doclang
                count = len(segments)
                noun = "segment" if count == 1 else "segments"
                yield _frame(
                    state,
                    status=f"Transcribing — {count} {noun}…",
                    tone="busy",
                )
        except Exception as exc:
            traceback.print_exc()
            yield _frame(
                {**state, "complete": True},
                status=f"Transcription failed: {exc or exc.__class__.__name__}",
                tone="error",
            )
            return

        if _stop_requested(stop_key):
            count = len(state.get("segments", []))
            noun = "segment" if count == 1 else "segments"
            yield _frame(
                {**state, "complete": True},
                status=f"Stopped transcription after {count} {noun}.",
                tone="done",
            )
            return

        elapsed = time.perf_counter() - started
        count = len(state.get("segments", []))
        noun = "segment" if count == 1 else "segments"
        yield _frame(
            {**state, "complete": True},
            status=f"Transcribed {count} {noun} in {elapsed:.1f}s.",
            tone="done",
        )
        return

    for page in pages:
        state = {**state, "pages": pages}
        label = f"page {page['page_no']} of {len(pages)}"
        yield _frame(
            state,
            status=f"Converting {label} with {model_label(model_id)}…",
            tone="busy",
        )

        shown_elements = 0
        answer = ""
        page["written"] = ""
        print(
            f"[convert] start {label} model={model_id} source={state.get('source')!r}",
            flush=True,
        )
        try:
            for chunk, new_tokens in generate_doclang(
                prompt, page["path"], model_id, stop_key
            ):
                if _stop_requested(stop_key):
                    break
                answer = chunk
                page["tokens"].extend(new_tokens)
                written = clean_model_response(html.unescape(answer))
                if written == page["written"]:
                    continue
                page["written"] = written
                # Well-formed as far as it is written, for an export meanwhile, and to count its elements.
                markup, count = stream_document(written)
                shown_elements = count
                page["doclang"] = markup
                noun = "element" if count == 1 else "elements"
                yield _frame(
                    state, status=f"Converting {label} — {count} {noun}…", tone="busy"
                )
        except Exception as exc:
            # Keep what streamed so far on screen; the status line carries the
            # reason. The traceback goes to the Space log.
            print(
                f"[convert] FAILED {label} model={model_id} after "
                f"{time.perf_counter() - started:.1f}s, {len(answer)} chars: {exc!r}",
                flush=True,
            )
            traceback.print_exc()
            # Done, as far as it got: the viewer stops showing it as being written.
            yield _frame(
                {**state, "complete": True},
                status=f"Page {page['page_no']} failed: {exc or exc.__class__.__name__}",
                tone="error",
            )
            return

        if _stop_requested(stop_key):
            # Stopped: what is written so far, closed, is the document; the pages after it stay empty.
            page["written"] = clean_model_response(html.unescape(answer))
            page["doclang"], count = (
                stream_document(page["written"]) if page["written"] else ("", 0)
            )
            print(
                f"[convert] stopped {label} model={model_id} after {time.perf_counter() - started:.1f}s",
                flush=True,
            )
            noun = "element" if count == 1 else "elements"
            yield _frame(
                {**state, "pages": pages, "complete": True},
                status=f"Stopped on {label}, after {count} {noun}.",
                tone="done",
            )
            return

        page["doclang"] = clean_model_response(html.unescape(answer))
        page["written"] = page["doclang"]
        print(
            f"[convert] done {label} model={model_id} in "
            f"{time.perf_counter() - started:.1f}s, {len(answer)} chars, "
            f"{shown_elements} elements",
            flush=True,
        )
        yield _frame(state, status=f"Converted {label}.", tone="busy")

    elapsed = time.perf_counter() - started
    noun = "page" if len(pages) == 1 else "pages"
    yield _frame(
        {**state, "pages": pages, "complete": True},
        status=f"Converted {len(pages)} {noun} in {elapsed:.1f}s.",
        tone="done",
    )


def prompt_label_html() -> str:
    """ "Prompt", before the box, with how to write one on hover."""
    tasks = ", ".join(name for name, _ in DOCLANG_TASKS)
    hint = f"{DEFAULT_PROMPT} for the whole page, or {DEFAULT_PROMPT} [<task>, …] for some tasks only: {tasks}"
    return f'<label class="vw-prompt-label cds--label" title="{html.escape(hint, quote=True)}">Prompt</label>'


def download_menu_html(files: list[tuple[str, Path]] | None = None) -> str:
    """Download, a button with a menu of the formats (the head script opens it); hidden with nothing converted."""
    if not files:
        return '<div class="vw-dl-menu"><button type="button" class="vw-dl cds--btn cds--btn--secondary cds--btn--sm" disabled>Download</button></div>'
    items = "".join(
        f'<a class="vw-dl-item cds--overflow-menu-options__btn" role="menuitem" href="/gradio_api/file={html.escape(str(path), quote=True)}'
        f'?v={path.stat().st_mtime_ns}" download="{html.escape(path.name, quote=True)}">'
        f'{html.escape(label)}<span class="vw-dl-ext">.{html.escape(path.suffix.lstrip("."))}</span></a>'
        for label, path in files
    )
    return (
        '<div class="vw-dl-menu">'
        '<button type="button" class="vw-dl cds--btn cds--btn--secondary cds--btn--sm" aria-haspopup="menu" aria-expanded="false">Download</button>'
        f'<div class="vw-dl-list cds--overflow-menu-options" role="menu" hidden>{items}</div></div>'
    )


def on_edit(markup: str, state: dict) -> tuple:
    """Take the DocLang the user edited in the viewer as the document: the downloads that follow are of the edit.

    The viewer reports its whole document (see `viewer_edit.js`); it goes back to the pages it came from, split at
    its page breaks. Only a finished conversion is edited, so what arrives while a new one runs is ignored.
    """
    pages = state.get("pages") or []
    if not markup or not state.get("complete") or state.get("is_media") or not pages:
        return state, gr.skip()
    try:
        fragments = split_markup(markup, len(pages))
    except ExportError as exc:
        return state, status_html(str(exc), tone="error")
    # The model's tokens no longer describe the text.
    edited = [
        {**page, "doclang": fragment, "written": fragment, "tokens": []}
        for page, fragment in zip(pages, fragments, strict=True)
    ]
    state = {
        **state,
        "pages": edited,
        "status": "Edited: Download has your changes.",
        "tone": "done",
    }
    return state, status_html(state["status"], tone="done")


def on_export(state: dict) -> tuple:
    """Write the document in every download format, for Download's menu, or grey Download out.

    Runs after a conversion: the menu links the files, so a click downloads at once.
    """
    status = status_html(state.get("status", ""), tone=state.get("tone", "idle"))
    pages = converted_pages(state.get("pages") or [])
    if not pages or not state.get("scratch"):
        return download_menu_html(), status

    name = export_stem(state.get("source", ""))
    files, failed = [], []
    for label, fmt in EXPORT_CHOICES:
        try:
            files.append(
                (
                    label,
                    export_document(
                        pages, fmt, Path(state["scratch"]) / "export", name=name
                    ),
                )
            )
        except (
            Exception
        ) as exc:  # packing or docling-core: the only things that can fail here
            failed.append(f"{label} export failed: {exc}")
    # The whole conversion in one file, to open again with Restore (the original, the pages, the DocLang).
    try:
        files.append(("Session", save_session(state, Path(state["scratch"]) / "export", name=name)))
    except (SessionError, OSError) as exc:
        failed.append(f"Session export failed: {exc}")
    if failed:
        status = status_html(" ".join(failed), tone="error")
    return download_menu_html(files), status


def on_openrag(state: dict) -> None:
    """Upload the converted document, as Markdown, to OpenRAG; the result shows as a toast."""
    pages = converted_pages(state.get("pages") or [])
    if not pages or not state.get("scratch"):
        gr.Warning("Convert a document before uploading it to OpenRAG.")
        return
    try:
        markdown = export_document(
            pages,
            "md",
            Path(state["scratch"]) / "export",
            name=export_stem(state.get("source", "")),
        )
        upload_markdown(markdown)
    except OpenRAGError as exc:
        gr.Warning(str(exc))
    except Exception as exc:  # docling-core export
        gr.Warning(f"Markdown export failed: {exc}")
    else:
        gr.Info(f"Uploaded {markdown.name} to OpenRAG.")


def on_restore(upload, previous: dict, request: gr.Request = None) -> tuple:
    """Open a saved session as if it had just been converted: the viewer, Download and OpenRAG work on it as usual.

    The document on screen is only replaced once the session has opened; a bad file leaves it as it is.
    """
    previous = previous or empty_state()
    if not upload:
        return _frame(previous)
    if (request.session_hash if request is not None else "") in _converting:
        return _frame(previous, status="Wait for the conversion to finish, or stop it, before restoring.", tone="error")
    scratch = _session_dir()
    try:
        state = load_session(upload, scratch)
    except SessionError as exc:
        shutil.rmtree(scratch, ignore_errors=True)
        return _frame(previous, status=str(exc), tone="error")
    shutil.rmtree(previous.get("scratch") or "", ignore_errors=True)
    model = f" with {model_label(state['model'])}" if state["model"] else ""
    return _frame(state, status=f"Restored {state['source'] or 'the session'}, converted{model}.", tone="done")


def on_model(model_id: str, state: dict) -> tuple:
    label = model_label(model_id)
    status = (
        f"{label} selected — press Convert to re-run this file."
        if state.get("pages")
        else f"{label} selected."
    )
    return _frame(state, status=status)


with gr.Blocks(title=TITLE, fill_height=True) as demo:
    doc_state = gr.State(empty_state())

    # `vw-app` scopes most of the stylesheet, so it has to sit on a real element.
    # `gr.Blocks` takes `elem_classes` through **kwargs and then never emits it,
    # so putting it up there silently kills every `.vw-app …` rule.
    with gr.Column(elem_classes=["vw-app", "vw-shell"]):
        gr.HTML(tag_palette_html(), padding=False, elem_classes=["vw-tag-palette"])
        # One toolbar, like docling-ocr-agent's topbar. Each control sits in its
        # own Column: Gradio merges consecutive Checkbox/Textbox/Dropdown into a
        # single bordered `.form` group otherwise, which stacks the whole bar.
        with gr.Row(elem_classes=["vw-topbar"]):
            # Back to the viewer's start screen, once a document is open (app.css).
            with gr.Column(
                scale=0, min_width=78, elem_classes=["vw-cell vw-back-host"]
            ):
                back_btn = gr.Button(
                    "← Back", variant="secondary", elem_classes=["vw-back"]
                )
            # Product title, aligned to the left like in the Carbon UI shell.
            gr.HTML(
                f'<span class="vw-title cds--header__name">'
                f'<span class="cds--header__name-prefix">IBM</span>&nbsp;{html.escape(TITLE)}</span>',
                padding=False,
                elem_classes=["vw-title-host"],
            )
            # Paste a YouTube video URL: it is downloaded into YOUTUBE_DOWNLOAD_DIR, then transcribed.
            with gr.Column(scale=0, min_width=240, elem_classes=["vw-cell vw-youtube-host"]):
                youtube_box = gr.Textbox(
                    show_label=False,
                    placeholder="Paste a YouTube video URL",
                    lines=1,
                    max_lines=1,
                    container=False,
                    elem_classes=["vw-youtube-box"],
                )
            with gr.Column(scale=0, min_width=96, elem_classes=["vw-cell vw-youtube-btn-host"]):
                youtube_btn = gr.Button("Transcribe", variant="secondary", elem_classes=["vw-youtube"])
            # Only while a conversion runs (app.css, by the busy status), whether Advanced is open or not.
            with gr.Column(
                scale=0,
                min_width=64,
                elem_classes=["vw-cell vw-send-host vw-stop-host"],
            ):
                stop_btn = gr.Button(
                    "Stop",
                    variant="secondary",
                    elem_classes=["vw-send", "vw-stop"],
                )
            # Download: a menu of the formats, each written ahead (on_export).
            with gr.Column(scale=0, min_width=88, elem_classes=["vw-cell vw-dl-host"]):
                download_menu = gr.HTML(download_menu_html(), padding=False)
            # Opens a saved session (a `.dcsession` from Download > Session); hidden while a conversion runs.
            with gr.Column(scale=0, min_width=96, elem_classes=["vw-cell vw-restore-host"]):
                restore_btn = gr.UploadButton(
                    "Restore",
                    file_types=[SESSION_SUFFIX],
                    file_count="single",
                    type="filepath",
                    variant="secondary",
                    elem_classes=["vw-restore"],
                )
            # Next to Download: the Markdown to OpenRAG (hidden with Download, app.css). Not there at all
            # unless OPENRAG_URL and OPENRAG_API_KEY are set.
            with gr.Column(
                scale=0,
                min_width=150,
                visible=openrag_configured(),
                elem_classes=["vw-cell vw-openrag-host"],
            ):
                openrag_btn = gr.Button(
                    "Upload to OpenRAG",
                    variant="secondary",
                    elem_classes=["vw-openrag"],
                )
            # Opens the row below (the head script).
            with gr.Column(
                scale=0, min_width=96, elem_classes=["vw-cell vw-advanced-host"]
            ):
                gr.Button(
                    "Advanced", variant="secondary", elem_classes=["vw-advanced-toggle"]
                )

        # Advanced options, out of sight until opened (or `?advanced=on`, or as left in this browser): the document and
        # how its conversion goes at the left; the prompt, the checkpoint and Convert, to run it again with them, and
        # Reset all, at the right.
        with gr.Row(elem_classes=["vw-topbar", "vw-advanced"]):
            with gr.Column(scale=0, min_width=0, elem_classes=["vw-doc-host"]):
                doc_label = gr.HTML("", padding=False)
            with gr.Column(scale=1, min_width=0, elem_classes=["vw-status-host"]):
                status_bar = gr.HTML("", padding=False)
            gr.HTML(
                prompt_label_html(),
                padding=False,
                elem_classes=["vw-prompt-label-host"],
            )
            with gr.Column(
                scale=0, min_width=150, elem_classes=["vw-cell vw-prompt-host"]
            ):
                prompt_box = gr.Textbox(
                    value=DEFAULT_PROMPT,
                    show_label=False,
                    placeholder=DEFAULT_PROMPT,
                    lines=1,
                    max_lines=1,
                    container=False,
                    elem_classes=["vw-prompt-box"],
                )
            with gr.Column(
                scale=0, min_width=240, elem_classes=["vw-cell vw-model-host"]
            ):
                model_pick = gr.Dropdown(
                    choices=MODEL_CHOICES,
                    value=DEFAULT_MODEL_ID,
                    show_label=False,
                    container=False,
                    filterable=False,
                    elem_classes=["vw-model-pick"],
                )
            # Hidden while converting, as Stop takes over (app.css).
            with gr.Column(
                scale=0, min_width=78, elem_classes=["vw-cell vw-send-host"]
            ):
                convert_btn = gr.Button(
                    "Convert",
                    variant="secondary",
                    elem_classes=["vw-send"],
                )
            # Everything back as at first (the head script confirms, and resets the viewer's and its own settings).
            with gr.Column(
                scale=0, min_width=0, elem_classes=["vw-cell vw-reset-host"]
            ):
                reset_btn = gr.Button(
                    "Reset all", variant="secondary", elem_classes=["vw-reset-all"]
                )

        # Errors, for everyone, whether Advanced is open or not.
        with gr.Row(elem_classes=["vw-docline"]):
            with gr.Column(scale=1, min_width=160, elem_classes=["vw-error-host"]):
                error_bar = gr.HTML("", padding=False)
        viewer_host = gr.HTML(
            viewer_frame_html(), elem_classes=["vw-viewer-host"], padding=False
        )
        viewer_payload = gr.HTML(
            viewer_payload_html(empty_state()),
            elem_classes=["vw-offscreen"],
            padding=False,
        )
        # The DocLang as edited in the viewer lands here (see the head script): never shown. Two lines, so a newline
        # in it is kept.
        edit_box = gr.Textbox(
            show_label=False,
            lines=2,
            max_lines=2,
            container=False,
            elem_classes=["vw-edit-box", "vw-offscreen"],
        )
        # Files dropped on the viewer land here (see the head script): never shown.
        dropzone = gr.File(
            show_label=False,
            file_count="single",
            file_types=list(UPLOAD_SUFFIXES),
            type="filepath",
            elem_classes=["vw-drop", "vw-offscreen"],
        )

    frame_outputs = [
        doc_state,
        status_bar,
        doc_label,
        viewer_payload,
        error_bar,
        viewer_host,
    ]
    export_outputs = [download_menu, status_bar]

    # Export runs twice per drop: once before inference, so a previous
    # document's file is not offered for the new one, and once at the end to
    # attach the file.
    dropzone.upload(
        on_upload,
        inputs=[dropzone, doc_state],
        outputs=frame_outputs,
        show_progress="hidden",
    ).then(
        reset_dropzone,
        outputs=[dropzone],
        show_progress="hidden",
    ).then(
        on_export,
        inputs=[doc_state],
        outputs=export_outputs,
        show_progress="hidden",
    ).then(
        on_convert,
        inputs=[prompt_box, doc_state, model_pick],
        outputs=frame_outputs,
        show_progress="hidden",
        concurrency_limit=1,
        concurrency_id="doclang-convert",
    ).then(
        on_export,
        inputs=[doc_state],
        outputs=export_outputs,
        show_progress="hidden",
    )

    # A saved session is a finished conversion: open it, then write its downloads.
    restore_btn.upload(
        on_restore,
        inputs=[restore_btn, doc_state],
        outputs=frame_outputs,
        show_progress="hidden",
    ).then(
        on_export,
        inputs=[doc_state],
        outputs=export_outputs,
        show_progress="hidden",
    )

    # Same chain as a dropped file: download, open, export, transcribe, export.
    gr.on(
        triggers=[youtube_btn.click, youtube_box.submit],
        fn=on_youtube,
        inputs=[youtube_box, doc_state],
        outputs=frame_outputs,
        trigger_mode="once",
        show_progress="hidden",
        concurrency_limit=1,
        concurrency_id="youtube-download",
    ).success(
        on_export,
        inputs=[doc_state],
        outputs=export_outputs,
        show_progress="hidden",
    ).then(
        on_convert,
        inputs=[prompt_box, doc_state, model_pick],
        outputs=frame_outputs,
        show_progress="hidden",
        concurrency_limit=1,
        concurrency_id="doclang-convert",
    ).then(
        on_export,
        inputs=[doc_state],
        outputs=export_outputs,
        show_progress="hidden",
    )

    gr.on(
        triggers=[convert_btn.click, prompt_box.submit],
        fn=on_convert,
        inputs=[prompt_box, doc_state, model_pick],
        outputs=frame_outputs,
        trigger_mode="once",
        show_progress="hidden",
        concurrency_limit=1,
        concurrency_id="doclang-convert",
    ).then(
        on_export,
        inputs=[doc_state],
        outputs=export_outputs,
        show_progress="hidden",
    )

    # An edit in the viewer: the document and its downloads follow. Not queued behind a conversion (there is none to
    # edit then), and a burst of edits runs as its last one.
    edit_box.input(
        on_edit,
        inputs=[edit_box, doc_state],
        outputs=[doc_state, status_bar],
        trigger_mode="always_last",
        show_progress="hidden",
        concurrency_limit=1,
        concurrency_id="doclang-export",
    ).then(
        on_export,
        inputs=[doc_state],
        outputs=export_outputs,
        show_progress="hidden",
        concurrency_limit=1,
        concurrency_id="doclang-export",
    )

    openrag_btn.click(
        on_openrag,
        inputs=[doc_state],
        show_progress="hidden",
        concurrency_limit=1,
        concurrency_id="openrag-upload",
    )

    # Not queued: it must not wait behind the conversion it stops.
    stop_btn.click(on_stop, show_progress="hidden", queue=False)
    # Not queued, as Stop; the head script sends the viewer back to its start screen.
    back_btn.click(
        on_close,
        outputs=[*frame_outputs, download_menu],
        show_progress="hidden",
        queue=False,
    )
    reset_btn.click(
        on_reset,
        outputs=[*frame_outputs, download_menu, prompt_box, model_pick],
        show_progress="hidden",
        queue=False,
    )

    model_pick.change(
        on_model,
        inputs=[model_pick, doc_state],
        outputs=frame_outputs,
        show_progress="hidden",
    )


if __name__ == "__main__":
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    demo.queue(max_size=20)
    # The embedded viewer fetches page images from the session scratch dirs.
    # The pinned viewer is served with it.
    # Gradio 6 takes the look at launch, not in the Blocks constructor.
    launch_kwargs: dict = {
        "allowed_paths": [
            str(SCRATCH_ROOT),
            *([str(VIEWER_DIR)] if VIEWER_DIR else []),
        ],
        "css_paths": Path(__file__).parent / "app.css",
        "head": HEAD,
        "theme": theme,
    }
    if not os.environ.get("SPACE_ID"):
        # 127.0.0.1, not 0.0.0.0: browsers treat http://0.0.0.0 as insecure, where the viewer's
        # `crypto.randomUUID` is missing and it never leaves its start screen.
        launch_kwargs["server_name"] = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
        if os.environ.get("GRADIO_SERVER_PORT"):
            launch_kwargs["server_port"] = int(os.environ["GRADIO_SERVER_PORT"])
    demo.launch(**launch_kwargs)
