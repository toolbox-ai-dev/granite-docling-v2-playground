"""DCLX / JSON / HTML / Markdown exports of a converted document.

DCLX holds the markup as the model predicted it, with its page images, packed
with the DocLang SDK (``doclang.pack``): nothing is parsed or rewritten.

JSON, HTML and Markdown go through docling-core. The playground converts one page at
a time, so they deserialize each page's doclang into its own
:class:`DoclingDocument` and then concatenate them —
``DoclingDocument.concatenate`` renumbers pages and rewrites every reference,
which a hand-rolled merge would have to repeat.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from docling_core.types.doc import DoclingDocument

# (label, value) for the toolbar dropdown. The value doubles as the suffix.
EXPORT_CHOICES: list[tuple[str, str]] = [
    ("DCLX", "dclx"),
    ("JSON", "json"),
    ("HTML", "html"),
    ("Markdown", "md"),
]
EXPORT_VALUES: tuple[str, ...] = tuple(value for _, value in EXPORT_CHOICES)
DEFAULT_EXPORT = "dclx"

_FRAGMENT_RE = re.compile(r"<doclang\b[^>]*>.*</doclang>", re.DOTALL | re.IGNORECASE)
_DOCLANG_ROOT = re.compile(r"^\s*<doclang\b[^>]*>|</doclang>\s*$")
_ROOT_OPEN = re.compile(r"^\s*(?:<\?xml[^>]*\?>\s*)?<doclang\b[^>]*?(/?)>", re.IGNORECASE)
_ROOT_CLOSE = re.compile(r"</doclang>\s*$", re.IGNORECASE)
_PAGE_BREAK = re.compile(r"<page_break\s*/>")
# A piece of markup: CDATA, a comment, a processing instruction, or a tag (its attributes may hold a ">").
_MARKUP_PIECE = re.compile(
    r"<!\[CDATA\[.*?\]\]>|<!--.*?-->|<\?.*?\?>|<(/?)([^\s/>]+)((?:\"[^\"]*\"|'[^']*'|[^>\"'])*)>",
    re.DOTALL,
)
_UNSAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")


class ExportError(RuntimeError):
    """An export that cannot be produced: nothing converted, or a bad format."""


def doclang_fragment(text: str) -> str:
    """The ``<doclang>…</doclang>`` element of a model answer, or ``""``."""
    match = _FRAGMENT_RE.search(text or "")
    return match.group(0) if match else ""


def export_stem(source: str) -> str:
    """A filename stem for the download, taken from the uploaded file."""
    stem = Path(source or "").stem
    cleaned = _UNSAFE_STEM_RE.sub("-", stem).strip("-._")
    return cleaned or "document"


def split_markup(markup: str, count: int) -> list[str]:
    """The pages of an edited document: ``count`` ``<doclang>…</doclang>`` fragments, split at its page breaks.

    A page the edit left empty is ``""`` (as an unconverted one). Page breaks added or removed in the edit do not
    change how many pages there are, as their images do not: the pages left over join the last one, missing ones
    are empty.
    """
    opening = _ROOT_OPEN.match(markup or "")
    if not opening or count < 1:
        raise ExportError("Not a DocLang document.")
    body = "" if opening.group(1) else _ROOT_CLOSE.sub("", markup[opening.end() :])
    parts = _PAGE_BREAK.split(body)
    if len(parts) > count:
        parts[count - 1 :] = ["<page_break/>".join(parts[count - 1 :])]
    parts += [""] * (count - len(parts))
    # The whitespace between the root's children is layout (format_markup puts it there): not kept in the pages.
    return [f"<doclang>{part.strip()}</doclang>" if part.strip() else "" for part in parts]


class _Node:
    """A piece of a document's source: text, something else (a comment, a declaration) or an element."""

    __slots__ = ("kind", "start", "end", "name", "open_end", "close_start", "children")

    def __init__(self, kind: str, start: int, end: int, name: str = "") -> None:
        self.kind, self.start, self.end, self.name = kind, start, end, name
        self.open_end, self.close_start = end, None
        self.children: list[_Node] = []


def _parse_markup(markup: str) -> list[_Node] | None:
    """The document's nodes with their places in the source, or None if its tags do not pair up."""
    root = _Node("element", 0, len(markup))
    stack, pos = [root], 0

    def text_to(end: int) -> None:
        if end > pos:
            stack[-1].children.append(_Node("text", pos, end))

    for piece in _MARKUP_PIECE.finditer(markup):
        closing, name, rest = piece.groups()
        if name is None and piece.group(0).startswith("<![CDATA["):
            continue  # text, with the text around it
        text_to(piece.start())
        pos = piece.end()
        if name is None or name.startswith("!"):  # a comment, an instruction, a declaration
            stack[-1].children.append(_Node("other", piece.start(), piece.end()))
        elif closing:
            if len(stack) < 2 or stack[-1].name != name:
                return None
            node = stack.pop()
            node.close_start, node.end = piece.start(), piece.end()
        else:
            node = _Node("element", piece.start(), piece.end(), name)
            stack[-1].children.append(node)
            if not rest.rstrip().endswith("/"):
                stack.append(node)
    text_to(len(markup))
    return root.children if len(stack) == 1 else None


# What the Visual tab puts on lines of its own, and where whitespace between them is layout (DocLang 0.9 ignores
# whitespace at the edges of a block's text, around its head, and between the items of lists and tables).
_HEAD_TAGS = frozenset({"label", "thread", "h_thread", "xref", "href", "layer", "location", "custom"})
_TEXT_TAGS = frozenset(
    {
        "text", "heading", "footnote", "page_header", "page_footer", "formula", "code", "field_heading", "key",
        "value", "hint", "marker", "caption", "description", "summary",
    }
)  # fmt: skip
_CONTAINER_TAGS = frozenset(
    {"doclang", "list", "table", "index", "tabular", "picture", "group", "field_region", "field_item"}
)
_VIRTUAL_TEXT_TAGS = frozenset({"list", "table", "index", "tabular"})
_DELIMITER_TAGS = frozenset(
    {"ldiv", "fcel", "ecel", "ched", "rhed", "corn", "srow", "lcel", "ucel", "xcel", "nl", "bdiv"}
)
_LINE_TAGS = _HEAD_TAGS | _TEXT_TAGS | _CONTAINER_TAGS | _DELIMITER_TAGS | {"page_break"}
_INDENT = "  "


def _format_lines(node: _Node, depth: int, markup: str, out: list[str]) -> None:
    pad = _INDENT * depth
    raw = markup[node.start : node.end]
    kids = [c for c in node.children if c.kind != "text" or markup[c.start : c.end].strip()]
    if node.kind != "element" or node.close_start is None or not kids:
        out.append(pad + raw.strip())
        return
    opening, closing = markup[node.start : node.open_end], markup[node.close_start : node.end]

    if node.name in _TEXT_TAGS:
        heads = 0
        while heads < len(kids) and kids[heads].kind == "element" and kids[heads].name in _HEAD_TAGS:
            heads += 1
        if not heads:
            out.append(pad + raw)  # nothing to put on lines: its text stays as written
            return
        out.append(pad + opening)
        out.extend(f"{pad}{_INDENT}{markup[head.start : head.end]}" for head in kids[:heads])
        if kids[heads:]:
            out.append(f"{pad}{_INDENT}{markup[kids[heads].start : kids[-1].end].strip()}")
        out.append(pad + closing)
    elif node.name in _CONTAINER_TAGS:
        out.append(pad + opening)
        run: list[_Node] = []

        def flush() -> None:
            text = markup[run[0].start : run[-1].end].strip() if run else ""
            if text:
                out.append(f"{pad}{_INDENT}{text}")
            run.clear()

        virtual = node.name in _VIRTUAL_TEXT_TAGS
        for at, kid in enumerate(kids):
            own_line = (kid.kind == "element" and (node.name == "doclang" or kid.name in _LINE_TAGS)) or (
                kid.kind == "other" and node.name == "doclang"
            )
            # In a list item or a cell, an element that touches the text around it is part of that text.
            if own_line and virtual and kid.name in _TEXT_TAGS:
                after = kids[at + 1] if at + 1 < len(kids) else None
                touching = bool(run) and markup[run[-1].end - 1 : run[-1].end].strip() != ""
                own_line = not (
                    touching or (after is not None and after.kind == "text" and not markup[after.start].isspace())
                )
            if own_line:
                flush()
                _format_lines(kid, depth + 1, markup, out)
            else:
                run.append(kid)  # text (virtual text of a list item or a cell) with what is in it, as written
        flush()
        out.append(pad + closing)
    else:
        out.append(pad + raw)


def format_markup(markup: str) -> str:
    """The document laid out as the viewer's Visual tab shows it: an element's head, blocks, list items and cells on
    lines of their own, indented by depth.

    Only whitespace DocLang ignores is added or removed (between blocks, around an element's head, at the edges of
    its text, between list items and cells). A block's own text is kept as written, as a line break in it would read
    as a space. Anything that is not well-formed is returned as it is, and so is a document laid out already.
    """
    nodes = _parse_markup(markup or "")
    if nodes is None:
        return markup
    out: list[str] = []
    for node in nodes:
        if node.kind == "element":
            _format_lines(node, 0, markup, out)
        elif markup[node.start : node.end].strip():
            out.append(markup[node.start : node.end].strip())
    return "\n".join(out)


def document_markup(pages: list[dict]) -> str:
    """One DocLang document for all pages, as predicted: each page's markup, one after another, between page breaks."""
    bodies = [_DOCLANG_ROOT.sub("", page.get("doclang", "")) for page in pages or []]
    return "<doclang>" + "<page_break/>".join(bodies) + "</doclang>"


def _pack_dclx(pages: list[dict], target: Path) -> None:
    """The predicted markup and the page images it was predicted from, as a DocLang archive."""
    from doclang import pack

    images = {n: page["path"] for n, page in enumerate(pages, start=1) if Path(page.get("path", "")).is_file()}
    with tempfile.TemporaryDirectory() as tmp:
        markup = Path(tmp) / "document.xml"
        markup.write_text(document_markup(pages), encoding="utf-8")
        pack(markup, output=target, pages=images)


def converted_pages(pages: list[dict]) -> list[dict]:
    """The pages that actually carry doclang, in reading order."""
    return [page for page in pages or [] if doclang_fragment(page.get("doclang", ""))]


def _attach_page_image(doc: Any, path: str) -> None:
    """Give the page the raster it was predicted from.

    Boxes sit on doclang's square grid while the raster keeps the page's own
    aspect ratio, and docling scales bboxes per axis, so crops still line up.
    Without the raster an HTML or DCLX export has holes where figures belong.
    """
    from docling_core.types.doc.common.reference import ImageRef
    from PIL import Image, UnidentifiedImageError

    if not path or not Path(path).is_file():
        return
    try:
        with Image.open(path) as raster:
            page_image = raster.convert("RGB")
        ref = ImageRef.from_pil(page_image, dpi=96)
        for page in doc.pages.values():
            page.image = ref
    except (OSError, UnidentifiedImageError, ValueError):
        # Audio or video media files, or non-image rasters
        return


def document_from_pages(pages: list[dict], *, name: str = "document") -> DoclingDocument:
    """Deserialize every converted page and merge them into one document."""
    from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
    from docling_core.types.doc import DoclingDocument

    deserializer = DocLangDocDeserializer()
    docs = []
    for page in converted_pages(pages):
        doc = deserializer.deserialize_str(doclang_fragment(page["doclang"]))
        _attach_page_image(doc, page.get("path", ""))
        docs.append(doc)

    if not docs:
        raise ExportError("Convert a document before downloading it.")

    merged = docs[0] if len(docs) == 1 else DoclingDocument.concatenate(docs)
    merged.name = name
    return merged


def export_document(
    pages: list[dict],
    fmt: str,
    out_dir: str | Path,
    *,
    name: str = "document",
) -> Path:
    """Write the converted document as ``fmt`` and return the file to serve."""
    fmt = (fmt or DEFAULT_EXPORT).strip().lower()
    if fmt not in EXPORT_VALUES:
        raise ExportError(f"Unknown download format {fmt!r}.")

    target = Path(out_dir) / f"{name}.{fmt}"
    target.parent.mkdir(parents=True, exist_ok=True)

    if fmt == "dclx":
        if not converted_pages(pages):
            raise ExportError("Convert a document before downloading it.")
        _pack_dclx(pages, target)
        return target

    doc = document_from_pages(pages, name=name)
    if fmt == "html":
        from docling_core.types.doc.base import ImageRefMode

        doc.save_as_html(target, image_mode=ImageRefMode.EMBEDDED)
    elif fmt == "json":
        doc.save_as_json(target)
    else:
        doc.save_as_markdown(target)
    return target
