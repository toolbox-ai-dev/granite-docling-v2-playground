"""Turn one upload into the page images the model will see.

PDFs are rasterized with docling-parse's threaded renderer, so the demo shows
exactly the raster it feeds to the model. The worker pool finishes pages in
decode order rather than reading order, so completed pages are held back until
their predecessor is ready.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from pathlib import Path

from PIL import Image

# Pages converted per PDF. `MAX_PAGES=0` lifts the cap (the Space keeps 10: its GPU slot is short).
MAX_PAGES = int(os.environ.get("MAX_PAGES", "10")) or sys.maxsize
RENDER_SCALE = 2.0
from media_transcribe import MEDIA_SUFFIXES  # noqa: E402

IMAGE_SUFFIXES = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
)
UPLOAD_SUFFIXES = tuple(sorted(IMAGE_SUFFIXES | {".pdf"} | MEDIA_SUFFIXES))


class UnsupportedDocument(RuntimeError):
    """The upload is neither a raster page nor a PDF we can render."""


def is_pdf(path: str | Path) -> bool:
    """Suffix first, magic bytes for uploads that arrive without one."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        return True
    try:
        with path.open("rb") as handle:
            return handle.read(5) == b"%PDF-"
    except OSError:
        return False


def _docling_parse_module():
    try:
        from docling_parse import pdf_parser
    except ImportError as exc:  # pragma: no cover - environment problem, not logic
        raise UnsupportedDocument(
            "Rendering PDF pages needs docling-parse (pip install docling-parse)."
        ) from exc
    return pdf_parser


def pdf_page_count(pdf_path: str | Path) -> int:
    """Total pages in the PDF, before the demo page cap applies."""
    parser_module = _docling_parse_module()
    document = parser_module.DoclingPdfParser().load(str(pdf_path), lazy=True)
    try:
        return document.number_of_pages()
    finally:
        document.unload()


def page_total(path: str | Path) -> int:
    """Pages the upload holds: the PDF page count, or one for a raster page."""
    return pdf_page_count(path) if is_pdf(path) else 1


def render_pdf_pages(
    pdf_path: str | Path,
    *,
    max_pages: int = MAX_PAGES,
    scale: float = RENDER_SCALE,
) -> Iterator[tuple[int, Image.Image]]:
    """Yield ``(page_no, image)`` in reading order, one per rendered page."""
    parser_module = _docling_parse_module()
    wanted = min(max_pages, pdf_page_count(pdf_path))
    if wanted < 1:
        raise UnsupportedDocument("This PDF has no renderable pages.")

    render_config = parser_module.RenderConfig()
    render_config.render_text = True
    render_config.draw_text_bbox = False
    render_config.scale = scale

    parser = parser_module.DoclingThreadedPdfParser(
        parser_config=parser_module.ThreadedPdfParserConfig(
            render_config=render_config,
            threads=min(4, wanted),
        )
    )
    try:
        parser.load(str(pdf_path), page_numbers=list(range(1, wanted + 1)))
        held: dict[int, Image.Image] = {}
        expected = 1
        for result in parser.iterate_results():
            if not result.success:
                raise UnsupportedDocument(
                    f"docling-parse could not render page {result.page_number}: "
                    f"{result.error_message}"
                )
            held[result.page_number] = result.get_image().convert("RGB")
            while expected in held:
                yield expected, held.pop(expected)
                expected += 1
    finally:
        parser.unload_all()


def document_pages(
    path: str | Path, *, max_pages: int = MAX_PAGES
) -> Iterator[tuple[int, Image.Image]]:
    """Yield ``(page_no, image)`` for an upload, PDF or single raster page."""
    path = Path(path)
    if is_pdf(path):
        yield from render_pdf_pages(path, max_pages=max_pages)
        return
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise UnsupportedDocument(
            f"Unsupported file type '{path.suffix or path.name}'. "
            "Drop a PNG, JPG or PDF."
        )
    with Image.open(path) as opened:
        yield 1, opened.convert("RGB")
