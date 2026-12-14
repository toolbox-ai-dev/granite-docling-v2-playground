"""Unit tests for src/ui.py."""

from __future__ import annotations

import html

from ui import (
    DOCLANG_TASKS,
    _canonical_task,
    _invented_rgb,
    _luminance,
    _mix_white,
    _normalize_element,
    _readable_ink,
    _rgb_css,
    _tag_rgb,
    doc_label_html,
    looks_like_doclang_prompt,
    normalize_doclang_prompt,
    status_html,
    stream_document,
    tag_palette_html,
    tag_pill_html,
)


def test_normalize_element():
    assert _normalize_element("section_header_level_1") == "section_header"
    assert _normalize_element("heading") == "section_header"
    assert _normalize_element("title") == "section_header"
    assert _normalize_element("ldiv") == "list_item"
    assert _normalize_element("list_item") == "list_item"
    assert _normalize_element("paragraph") == "paragraph"


def test_color_utilities():
    rgb = (255, 0, 0)
    assert _rgb_css(rgb) == "rgb(255, 0, 0)"
    mixed = _mix_white(rgb, 0.5)
    assert mixed == (255, 128, 128)
    lum = _luminance((255, 255, 255))
    assert 0.99 <= lum <= 1.0
    ink = _readable_ink((255, 255, 255))
    assert _luminance(ink) <= 0.35
    inv = _invented_rgb("custom_tag")
    assert len(inv) == 3


def test_tag_rgb():
    assert _tag_rgb("location") == (105, 112, 119)
    assert _tag_rgb("loc_123") == (105, 112, 119)
    assert _tag_rgb("ocr") == (0, 125, 122)
    assert _tag_rgb("heading") == (218, 30, 40)
    # Unknown tag gets stable invented color
    assert isinstance(_tag_rgb("unknown_random_tag"), tuple)


def test_tag_pill_html():
    pill = tag_pill_html("ocr")
    assert '<span class="tag-pill cds--tag"' in pill
    assert "&lt;ocr&gt;" in pill


def test_canonical_task():
    assert _canonical_task("") is None
    assert _canonical_task("form") is None  # Dropped task
    assert _canonical_task("key_value") is None  # Dropped task
    assert _canonical_task("ocr") == "ocr"
    assert _canonical_task("<ocr>") == "ocr"
    assert _canonical_task("latex") == "formula"
    assert _canonical_task("math") == "formula"
    assert _canonical_task("tables") == "table"
    assert _canonical_task("codes") == "code"
    assert _canonical_task("detail") == "detailed"
    # Single prefix match
    assert _canonical_task("for") == "formula"
    # Ambiguous or invalid
    assert _canonical_task("xyz123") is None


def test_looks_like_doclang_prompt():
    assert looks_like_doclang_prompt("<doclang>")
    assert looks_like_doclang_prompt("doclang")
    assert looks_like_doclang_prompt("<doc")
    assert not looks_like_doclang_prompt("Extract summary from page")


def test_normalize_doclang_prompt():
    assert normalize_doclang_prompt("") == "<doclang>"
    assert normalize_doclang_prompt("   ") == "<doclang>"
    assert normalize_doclang_prompt("<doclang>") == "<doclang>"
    assert normalize_doclang_prompt("doclang") == "<doclang>"
    assert normalize_doclang_prompt("<doclang> []") == "<doclang>"
    assert normalize_doclang_prompt("<doclang> [ocr, table]") == "<doclang> [<ocr>, <table>]"
    assert normalize_doclang_prompt("doclang [latex, read]") == "<doclang> [<formula>, <ocr>]"
    assert normalize_doclang_prompt("<doclang> [invalid_task]") == "<doclang>"
    # Free-form queries are preserved trimmed
    assert normalize_doclang_prompt("What is this document?") == "What is this document?"


def test_tag_palette_html():
    palette = tag_palette_html()
    assert 'id="doclang-tag-palette"' in palette
    assert 'data-tag="doclang"' in palette
    for name, _ in DOCLANG_TASKS:
        assert f'data-tag="{name}"' in palette


def test_stream_document():
    # Empty partial
    doc, count = stream_document("")
    assert doc == ""
    assert count == 0

    # Partial with unclosed elements
    partial = "<doclang><paragraph><text>Hello world"
    doc, count = stream_document(partial)
    assert count == 1
    assert doc == "<doclang><paragraph><text>Hello world</text></paragraph></doclang>"

    # Partial with CDATA
    partial_cdata = "<doclang><code_block><![CDATA[def hello():\n  return 42"
    doc, count = stream_document(partial_cdata)
    assert doc.endswith("]]></code_block></doclang>")

    # Partial with comments and void tags
    partial_void = "<doclang><otsl><srow><fcel>Header</fcel><nl/>"
    doc, count = stream_document(partial_void)
    assert doc.startswith("<doclang>")
    assert doc.endswith("</doclang>")

    # Partial ending with cut off entity or tag
    partial_cut = "<doclang><text>Hello &am"
    doc, count = stream_document(partial_cut)
    assert doc == "<doclang><text>Hello </text></doclang>"


def test_status_html():
    assert status_html("") == ""
    idle = status_html("Ready to convert", tone="idle")
    assert 'class="st-bar st-idle"' in idle
    assert "Ready to convert" in idle
    assert "st-spinner" not in idle

    busy = status_html("Converting page 1...", tone="busy")
    assert 'class="st-bar st-busy"' in busy
    assert "st-spinner" in busy

    error = status_html("Conversion failed", tone="error")
    assert 'class="st-bar st-error"' in error


def test_doc_label_html():
    assert doc_label_html({}) == ""
    assert doc_label_html({"source": "sample.pdf", "pages": [{}, {}]}) == (
        f'<span class="vw-doc-name">{html.escape("sample.pdf · 2 pages")}</span>'
    )
    assert doc_label_html({"source": "image.png", "pages": [{}]}) == (
        f'<span class="vw-doc-name">{html.escape("image.png · 1 page")}</span>'
    )
