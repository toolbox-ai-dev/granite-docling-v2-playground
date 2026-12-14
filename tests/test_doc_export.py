"""Unit tests for src/doc_export.py."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

import pytest

from doc_export import (
    EXPORT_CHOICES,
    EXPORT_VALUES,
    ExportError,
    converted_pages,
    doclang_fragment,
    document_from_pages,
    document_markup,
    export_document,
    export_stem,
    format_markup,
    split_markup,
)

FIXTURE_PATH = Path(__file__).resolve().parent.parent / "data" / "dummy_page_output.doclang"


def test_export_choices_and_values():
    assert ("JSON", "json") in EXPORT_CHOICES
    assert ("DCLX", "dclx") in EXPORT_CHOICES
    assert ("HTML", "html") in EXPORT_CHOICES
    assert ("Markdown", "md") in EXPORT_CHOICES
    assert "json" in EXPORT_VALUES


def test_doclang_fragment():
    assert doclang_fragment("") == ""
    assert doclang_fragment("raw response without tags") == ""
    sample = "<doclang><paragraph>Text</paragraph></doclang>"
    assert doclang_fragment(f"Prefix {sample} Suffix") == sample


def test_export_stem():
    assert export_stem("") == "document"
    assert export_stem("my-report.pdf") == "my-report"
    assert export_stem("path/to/Sample File (v1) [2026].png") == "Sample-File-v1-2026"


def test_document_markup():
    pages = [
        {"doclang": "<doclang><p>Page 1</p></doclang>"},
        {"doclang": "<doclang><p>Page 2</p></doclang>"},
    ]
    markup = document_markup(pages)
    assert markup == "<doclang><p>Page 1</p><page_break/><p>Page 2</p></doclang>"


STRUCTURED = (
    '<doclang version="0.9"><text><location value="1"/><location value="2"/>Hello <bold>big</bold> world</text>'
    "<list><ldiv/>one<ldiv/>two <italic>x</italic></list>"
    "<table><fcel/>A<fcel/>B<nl/><fcel/>C<fcel/>D<nl/></table>"
    '<picture><location value="1"/><caption><location value="2"/>Cap</caption></picture>'
    "<page_break/><text>Tail</text></doclang>"
)


def test_format_markup_lays_the_document_out_as_the_visual_tab_does():
    assert format_markup(STRUCTURED).split("\n") == [
        '<doclang version="0.9">',
        "  <text>",
        '    <location value="1"/>',
        '    <location value="2"/>',
        "    Hello <bold>big</bold> world",
        "  </text>",
        "  <list>",
        "    <ldiv/>",
        "    one",
        "    <ldiv/>",
        "    two <italic>x</italic>",
        "  </list>",
        "  <table>",
        "    <fcel/>",
        "    A",
        "    <fcel/>",
        "    B",
        "    <nl/>",
        "    <fcel/>",
        "    C",
        "    <fcel/>",
        "    D",
        "    <nl/>",
        "  </table>",
        "  <picture>",
        '    <location value="1"/>',
        "    <caption>",
        '      <location value="2"/>',
        "      Cap",
        "    </caption>",
        "  </picture>",
        "  <page_break/>",
        "  <text>Tail</text>",
        "</doclang>",
    ]


def _meaning(markup: str):
    """What a document says once converted: formatting must not change it."""
    doc = document_from_pages([{"doclang": markup, "path": ""}])
    dumped = doc.export_to_dict()
    return (
        doc.export_to_markdown(),
        [t["text"] for t in dumped["texts"]],
        len(dumped["tables"]),
        len(dumped["pictures"]),
    )


@pytest.mark.parametrize(
    "markup",
    [
        STRUCTURED,
        FIXTURE_PATH.read_text(encoding="utf-8").strip(),
        "<doclang><list><ldiv/>a<formula>x</formula>b<ldiv/><text>Real</text></list></doclang>",
    ],
    ids=["structured", "fixture", "inline-in-list-item"],
)
def test_format_markup_does_not_change_what_the_document_says(markup):
    formatted = format_markup(markup)
    assert formatted != markup
    assert format_markup(formatted) == formatted
    assert _meaning(formatted) == _meaning(markup)


def test_format_markup_keeps_a_blocks_text_as_written():
    # A line break inside a block's text reads as a space: it is not added there.
    formatted = format_markup("<doclang><text>One <bold>two</bold> <![CDATA[<b>]]> a &amp; b</text></doclang>")
    assert formatted == "<doclang>\n  <text>One <bold>two</bold> <![CDATA[<b>]]> a &amp; b</text>\n</doclang>"
    assert format_markup("<doclang><text><![CDATA[<x>]]> c</text><!-- n --></doclang>").count("<!-- n -->") == 1


@pytest.mark.parametrize("markup", ["", "plain <", "<doclang>", "<doclang><text></doclang>", "<a></b>"])
def test_format_markup_returns_what_is_not_well_formed_as_it_is(markup):
    assert format_markup(markup) == markup


def test_split_markup_round_trips_formatted_markup():
    pages = [
        {"doclang": "<doclang><p>Page 1</p><p>More</p></doclang>"},
        {"doclang": "<doclang><p>Page 2</p></doclang>"},
    ]
    formatted = format_markup(document_markup(pages))
    assert "\n" in formatted
    split = split_markup(formatted, 2)
    # The line breaks between a page's blocks are layout, which DocLang ignores: nothing else differs.
    assert [re.sub(r">\s+<", "><", fragment) for fragment in split] == [p["doclang"] for p in pages]
    # And the pages make the same formatted document again.
    assert format_markup(document_markup([{"doclang": fragment} for fragment in split])) == formatted


def test_split_markup_round_trips_document_markup():
    pages = [
        {"doclang": "<doclang><p>Page 1</p></doclang>"},
        {"doclang": "<doclang><p>Page 2</p></doclang>"},
    ]
    assert split_markup(document_markup(pages), 2) == [p["doclang"] for p in pages]


def test_split_markup_keeps_the_page_count():
    two = "<doclang><p>A</p><page_break/><p>B</p></doclang>"
    # Fewer breaks than pages: the missing page is empty.
    assert split_markup("<doclang><p>A</p></doclang>", 2) == ["<doclang><p>A</p></doclang>", ""]
    # More breaks than pages: the rest joins the last page.
    assert split_markup(two, 1) == ["<doclang><p>A</p><page_break/><p>B</p></doclang>"]
    # A page the edit emptied.
    assert split_markup("<doclang><page_break/><p>B</p></doclang>", 2) == ["", "<doclang><p>B</p></doclang>"]


def test_split_markup_root_forms():
    assert split_markup('<?xml version="1.0"?>\n<doclang version="0.12"><p>A</p></doclang>\n', 1) == [
        "<doclang><p>A</p></doclang>"
    ]
    assert split_markup("<doclang/>", 2) == ["", ""]


@pytest.mark.parametrize("markup", ["", "plain text", "<html></html>"])
def test_split_markup_rejects_non_doclang(markup):
    with pytest.raises(ExportError):
        split_markup(markup, 1)


def test_converted_pages():
    pages = [
        {"doclang": "<doclang><p>Page 1</p></doclang>", "path": "p1.png"},
        {"doclang": "no doclang here", "path": "p2.png"},
    ]
    result = converted_pages(pages)
    assert len(result) == 1
    assert result[0]["path"] == "p1.png"


def test_export_document_all_formats():
    if not FIXTURE_PATH.is_file():
        pytest.skip("Fixture dummy_page_output.doclang not found")

    from PIL import Image

    raw_doclang = FIXTURE_PATH.read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmp_dir:
        img_path = Path(tmp_dir) / "page_1.png"
        Image.new("RGB", (200, 200), color="white").save(img_path)
        pages = [{"doclang": raw_doclang, "path": str(img_path)}]

        # Test DCLX
        dclx_path = export_document(pages, "dclx", tmp_dir, name="test_export")
        assert dclx_path.is_file()
        assert dclx_path.suffix == ".dclx"
        assert dclx_path.stat().st_size > 0

        # Test JSON
        json_path = export_document(pages, "json", tmp_dir, name="test_export")
        assert json_path.is_file()
        assert json_path.suffix == ".json"
        assert json_path.stat().st_size > 0
        content = json_path.read_text(encoding="utf-8")
        assert "DoclingDocument" in content

        # Test HTML
        html_path = export_document(pages, "html", tmp_dir, name="test_export")
        assert html_path.is_file()
        assert html_path.suffix == ".html"
        assert html_path.stat().st_size > 0

        # Test Markdown
        md_path = export_document(pages, "md", tmp_dir, name="test_export")
        assert md_path.is_file()
        assert md_path.suffix == ".md"
        assert md_path.stat().st_size > 0


def test_export_media_document_all_formats():
    with tempfile.TemporaryDirectory() as tmp_dir:
        media_path = Path(tmp_dir) / "recording.mp4"
        media_path.write_bytes(b"dummy mp4 media")
        media_doclang = "<doclang><page_header>Transcript: recording.mp4</page_header><text>[00:00 - 00:03] Hello world.</text></doclang>"
        pages = [{"doclang": media_doclang, "path": str(media_path)}]

        for fmt in ["dclx", "json", "html", "md"]:
            out_path = export_document(pages, fmt, tmp_dir, name="recording")
            assert out_path.is_file()
            assert out_path.stat().st_size > 0


def test_export_document_errors():
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Invalid format
        with pytest.raises(ExportError, match="Unknown download format"):
            export_document([], "invalid_fmt", tmp_dir)

        # Empty document for DCLX
        with pytest.raises(ExportError, match="Convert a document before"):
            export_document([], "dclx", tmp_dir)

        # Empty document for JSON/HTML/MD
        with pytest.raises(ExportError, match="Convert a document before"):
            document_from_pages([])
