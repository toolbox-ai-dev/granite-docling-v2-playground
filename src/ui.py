"""UI helpers for the playground's own chrome.

The page, its DocLang and the preview are drawn by the embedded DocLang viewer;
what is left here is the prompt (task names, aliases, the tag palette its
autocomplete colours from), the split of a live stream into what is safe to
show, and the status line.
"""

from __future__ import annotations

import colorsys
import hashlib
import html
import re


def _normalize_element(class_name: str) -> str:
    key = class_name.lower().split("_level")[0]
    if "section_header" in key or key in {"heading", "title"}:
        return "section_header"
    # `<ldiv>` is DocLang's list-item head; show it under a readable name.
    if key in {"ldiv", "list_item"}:
        return "list_item"
    return key


# Hues aligned with IBM Carbon Design System Tag color tokens (Blue, Cyan, Teal, Green,
# Magenta, Purple, Red, Cool Gray, Warm Gray).
TAG_RGB: dict[str, tuple[int, int, int]] = {
    # Red (Red 60: #DA1E28)
    "section_header": (218, 30, 40),
    "heading": (218, 30, 40),
    "title": (218, 30, 40),
    "marker": (218, 30, 40),
    # Magenta (Magenta 60: #D12772)
    "formula": (209, 39, 114),
    "checkbox": (209, 39, 114),
    # Purple (Purple 60: #8A3FFC)
    "layout": (138, 63, 252),
    "classification": (138, 63, 252),
    "list": (138, 63, 252),
    "list_item": (138, 63, 252),
    # Blue (Blue 60: #0F62FE)
    "doclang": (15, 98, 254),
    "reference": (15, 98, 254),
    "footnote": (15, 98, 254),
    # Cyan (Cyan 60: #0072C3)
    "table": (0, 114, 195),
    "tabular": (0, 114, 195),
    "otsl": (0, 114, 195),
    "form": (0, 114, 195),
    # Teal (Teal 60: #007D79)
    "ocr": (0, 125, 122),
    "handwriting": (0, 125, 122),
    # Green (Green 60: #198038)
    "code": (25, 128, 56),
    "smiles": (25, 128, 56),
    "page_footer": (25, 128, 56),
    "page_header": (25, 128, 56),
    # Warm Gray / Orange (Warm Gray / Orange 50: #EB620E)
    "caption": (198, 92, 0),
    "picture": (198, 92, 0),
    "chart": (198, 92, 0),
    "key_value": (198, 92, 0),
    "field_region": (198, 92, 0),
    # Cool Gray (Cool Gray 60: #697077)
    "text": (105, 112, 119),
    "paragraph": (105, 112, 119),
    "document_index": (105, 112, 119),
    "description": (105, 112, 119),
    "detailed": (105, 112, 119),
    "summary": (105, 112, 119),
    "location": (105, 112, 119),
}


def _rgb_css(rgb: tuple[int, int, int]) -> str:
    return "rgb({}, {}, {})".format(*rgb)


def _mix_white(rgb: tuple[int, int, int], weight: float) -> tuple[int, int, int]:
    return tuple(round(255 + (c - 255) * weight) for c in rgb)  # type: ignore[return-value]


def _luminance(rgb: tuple[int, int, int]) -> float:
    r, g, b = (c / 255 for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _readable_ink(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    r, g, b = rgb
    while _luminance((r, g, b)) > 0.34:
        r, g, b = round(r * 0.82), round(g * 0.82), round(b * 0.82)
    return (r, g, b)


def _invented_rgb(name: str) -> tuple[int, int, int]:
    """Stable pastel for tags docling-core does not visualize."""
    hue = int(hashlib.md5(name.encode("utf-8")).hexdigest()[:6], 16) % 360
    r, g, b = colorsys.hls_to_rgb(hue / 360, 0.62, 0.55)
    return (round(r * 255), round(g * 255), round(b * 255))


def _tag_rgb(name: str) -> tuple[int, int, int]:
    key = name.lower()
    if key == "location" or key.startswith("loc_"):
        return TAG_RGB["location"]
    if key in TAG_RGB:
        return TAG_RGB[key]
    return TAG_RGB.get(_normalize_element(key), _invented_rgb(key))


def tag_pill_html(name: str) -> str:
    """A DocLang task token as a Carbon-styled tag pill."""
    rgb = _tag_rgb(name)
    background = _rgb_css(_mix_white(rgb, 0.16))
    edge = _rgb_css(_mix_white(rgb, 0.45))
    ink = _rgb_css(_readable_ink(rgb))
    return (
        f'<span class="tag-pill cds--tag" style="background:{background};border-color:{edge};color:{ink}">'
        f"&lt;{html.escape(name)}&gt;</span>"
    )


# Tasks offered inside `<doclang> [ … ]`, in the order the composer suggests them.
DOCLANG_TASKS: list[tuple[str, str]] = [
    ("ocr", "read every line of text in place"),
    ("layout", "regions in reading order"),
    ("table", "tables as OTSL"),
    ("picture", "picture regions"),
    ("detailed", "full descriptions of pictures and charts"),
    ("formula", "formulas as LaTeX"),
    ("code", "code blocks with language"),
]


DOCLANG_TASK_NAMES: frozenset[str] = frozenset(name for name, _ in DOCLANG_TASKS)


# Retired prompt tasks — still ignored if someone types them (do not prefix-match
# `form` onto `formula`).
DOCLANG_DROPPED_TASKS: frozenset[str] = frozenset({"form", "forms", "key_value", "keyvalue", "kv"})


# Informal names people type inside `[…]` → the official task token.
DOCLANG_TASK_ALIASES: dict[str, str] = {
    "text": "ocr",
    "read": "ocr",
    "reading": "ocr",
    "ocr_text": "ocr",
    "regions": "layout",
    "boxes": "layout",
    "order": "layout",
    "reading_order": "layout",
    "tables": "table",
    "otsl": "table",
    "tabular": "table",
    "pictures": "picture",
    "image": "picture",
    "images": "picture",
    "img": "picture",
    "formulas": "formula",
    "latex": "formula",
    "math": "formula",
    "codes": "code",
    "details": "detailed",
    "detail": "detailed",
    "full": "detailed",
}


def _canonical_task(raw: str) -> str | None:
    """Map a typed token to an official `<doclang> [ … ]` task name."""
    name = re.sub(r"[^a-z0-9_]+", "_", (raw or "").strip().strip("<>").lower()).strip("_")
    if not name:
        return None
    if name in DOCLANG_DROPPED_TASKS:
        return None
    if name in DOCLANG_TASK_NAMES:
        return name
    if name in DOCLANG_TASK_ALIASES:
        return DOCLANG_TASK_ALIASES[name]
    prefix = [task for task in DOCLANG_TASK_NAMES if task.startswith(name)]
    if len(prefix) == 1:
        return prefix[0]
    alias_hits = [
        official
        for alias, official in DOCLANG_TASK_ALIASES.items()
        if alias.startswith(name)
    ]
    unique = list(dict.fromkeys(alias_hits))
    if len(unique) == 1:
        return unique[0]
    return None


def looks_like_doclang_prompt(prompt: str) -> bool:
    text = (prompt or "").strip().lower()
    return text.startswith("<doclang") or text.startswith("doclang") or text.startswith("<doc")


def normalize_doclang_prompt(prompt: str) -> str:
    """Canonical `<doclang>` / `<doclang> [<task>, …]` — close `[]`, fix names, drop extra space.

    Free-form questions that are not a DocLang prompt are left alone (trimmed).
    """
    text = (prompt or "").strip()
    if not text:
        return "<doclang>"
    if not looks_like_doclang_prompt(text):
        return text

    rest = re.sub(r"^<?\s*doclang\s*>?", "", text, flags=re.IGNORECASE).lstrip(">").strip()
    if not rest or rest in {"[", "[]"}:
        return "<doclang>"

    if rest.startswith("["):
        rest = rest[1:]
    if rest.endswith("]"):
        rest = rest[:-1]
    rest = rest.strip().strip(",")
    if not rest:
        return "<doclang>"

    tags: list[str] = []
    seen: set[str] = set()
    for part in rest.split(","):
        official = _canonical_task(part)
        if official and official not in seen:
            seen.add(official)
            tags.append(official)
    if not tags:
        return "<doclang>"
    inner = ", ".join(f"<{name}>" for name in tags)
    return f"<doclang> [{inner}]"


def tag_palette_html() -> str:
    """Hidden pill source the composer's autocomplete clones from."""
    entries = [("doclang", "convert the whole page", "root")]
    entries += [(tag, desc, "task") for tag, desc in DOCLANG_TASKS]
    items = "".join(
        '<span class="ac-tag" data-tag="{tag}" data-desc="{desc}" data-scope="{scope}">'
        "{pill}</span>".format(
            tag=html.escape(tag),
            desc=html.escape(desc),
            scope=scope,
            pill=tag_pill_html(tag),
        )
        for tag, desc, scope in entries
    )
    return f'<div id="doclang-tag-palette" hidden>{items}</div>'


_OTSL_SELF_CLOSING_TOKENS = ("fcel", "ecel", "ucel", "lcel", "xcel", "nl", "ched", "rhed", "srow", "corn")


_STREAM_ROOT_RE = re.compile(r"<\s*(doclang|doctag)\b[^>]*>", re.IGNORECASE)


_STREAM_TOKEN_RE = re.compile(
    r"<!\[CDATA\[.*?\]\]>"
    r"|<!--.*?-->"
    r"|<\s*/\s*([A-Za-z][\w.\-]*)\s*>"
    r"|<\s*([A-Za-z][\w.\-]*)((?:'[^']*'|\"[^\"]*\"|[^>'\"])*)>",
    re.DOTALL,
)


# Tokens the model never closes; treating them as open would stall the scan and
# freeze the stream on the element that contains them.
_STREAM_VOID_TAGS = frozenset(_OTSL_SELF_CLOSING_TOKENS) | {"location", "label", "br"}


_STREAM_LOC_TOKEN_RE = re.compile(r"loc_\d+", re.IGNORECASE)


def stream_document(partial: str) -> tuple[str, int]:
    """A live stream as a well-formed document, as far as it is written.

    Generation arrives token by token, so the tail is usually a half-written
    element. It is shown as if it closed here: the elements still open get
    their closing tags, innermost first, until the next tokens carry on. A tag,
    comment or entity cut off at the very end is left out until it is complete;
    a CDATA section is closed with the elements, its text showing as it comes. Returns the document (empty while nothing is written yet)
    and how many top-level elements it holds, the last one possibly unfinished.
    """
    text = partial or ""
    root_match = _STREAM_ROOT_RE.search(text)
    if root_match:
        root_tag = root_match.group(1)
        root_open = root_match.group(0)
        start = root_match.end()
    else:
        root_tag = "doclang"
        root_open = "<doclang>"
        start = 0

    # What is written in full: up to a markup construct or entity still open at
    # the end. A CDATA section still being written shows what it has (it is
    # closed with the elements): its text is not markup.
    end = len(text)
    cdata = text.rfind("<![CDATA[", start)
    in_cdata = cdata >= 0 and "]]>" not in text[cdata:]
    scan_end = cdata if in_cdata else end
    for opener, closer in (("<!--", "-->"), ("<", ">")):
        at = text.rfind(opener, start, scan_end)
        if at >= 0 and closer not in text[at:scan_end]:
            scan_end = end = at
    # An entity cut off can only be at the very end (an `&` before, in a CDATA
    # section say, is not one).
    if not in_cdata:
        amp = re.search(r"&[#\w]*$", text[start:end])
        if amp:
            end = start + amp.start()

    open_tags: list[str] = []
    count = 0
    for token in _STREAM_TOKEN_RE.finditer(text, start, scan_end):
        close_name, open_name, attrs = token.group(1), token.group(2), token.group(3)
        if close_name:
            if close_name.lower() == root_tag.lower():
                end = token.start()
                break
            names = [name.lower() for name in open_tags]
            if close_name.lower() in names:  # a stray closing tag closes nothing
                del open_tags[len(names) - 1 - names[::-1].index(close_name.lower()) :]
            continue
        if open_name is None:  # a comment or CDATA section
            continue
        if not open_tags:
            count += 1
        void = (
            (attrs or "").rstrip().endswith("/")
            or open_name.lower() in _STREAM_VOID_TAGS
            or bool(_STREAM_LOC_TOKEN_RE.fullmatch(open_name))
        )
        if not void:
            open_tags.append(open_name)

    if not count:
        return "", 0
    closing = ("]]>" if in_cdata and end > cdata else "") + "".join(f"</{name}>" for name in reversed(open_tags))
    return f"{root_open}{text[start:end]}{closing}</{root_tag}>", count


def status_html(message: str, *, tone: str = "idle") -> str:
    """One-line state readout above the output: converting, running, done, error."""
    if not message:
        return ""
    spinner = '<span class="st-spinner" aria-hidden="true"></span>' if tone == "busy" else ""
    return (
        f'<div class="st-bar st-{html.escape(tone, quote=True)}">'
        f'{spinner}<span class="st-text">{html.escape(message)}</span></div>'
    )


def doc_label_html(state: dict) -> str:
    """Centre of the top bar: which file is open."""
    source = state.get("source", "")
    if not source:
        return ""
    pages = state.get("pages") or []
    suffix = f" · {len(pages)} page{'s' if len(pages) != 1 else ''}" if pages else ""
    return f'<span class="vw-doc-name">{html.escape(source + suffix)}</span>'
