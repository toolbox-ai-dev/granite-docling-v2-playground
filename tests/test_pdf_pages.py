"""Unit tests for src/pdf_pages.py."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from PIL import Image

from pdf_pages import (
    IMAGE_SUFFIXES,
    UPLOAD_SUFFIXES,
    UnsupportedDocument,
    document_pages,
    is_pdf,
    page_total,
    pdf_page_count,
    render_pdf_pages,
)

MINIMAL_PDF_BYTES = (
    b"%PDF-1.4\n"
    b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
    b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
    b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Resources << >> >>\nendobj\n"
    b"xref\n0 4\n"
    b"0000000000 65535 f \n"
    b"0000000009 00000 n \n"
    b"0000000058 00000 n \n"
    b"0000000115 00000 n \n"
    b"trailer\n<< /Size 4 /Root 1 0 R >>\nstartxref\n199\n%%EOF"
)


def test_suffixes():
    assert ".pdf" in UPLOAD_SUFFIXES
    assert ".png" in IMAGE_SUFFIXES
    assert ".jpg" in IMAGE_SUFFIXES
    assert ".jpeg" in IMAGE_SUFFIXES


def test_is_pdf():
    with tempfile.TemporaryDirectory() as tmp_dir:
        pdf_file = Path(tmp_dir) / "test.pdf"
        pdf_file.write_bytes(MINIMAL_PDF_BYTES)
        assert is_pdf(pdf_file)

        # Magic bytes match without .pdf suffix
        no_ext = Path(tmp_dir) / "sample_without_ext"
        no_ext.write_bytes(MINIMAL_PDF_BYTES)
        assert is_pdf(no_ext)

        # Plain image
        img_file = Path(tmp_dir) / "test.png"
        img_file.write_bytes(b"\x89PNG\r\n\x1a\n...")
        assert not is_pdf(img_file)

        # Nonexistent
        assert not is_pdf(Path(tmp_dir) / "nonexistent.file")


def test_document_pages_raster_image():
    with tempfile.TemporaryDirectory() as tmp_dir:
        img_path = Path(tmp_dir) / "test.png"
        img = Image.new("RGB", (100, 100), color="white")
        img.save(img_path)

        assert page_total(img_path) == 1
        pages = list(document_pages(img_path))
        assert len(pages) == 1
        page_no, page_img = pages[0]
        assert page_no == 1
        assert page_img.size == (100, 100)

        # Unsupported file extension
        txt_path = Path(tmp_dir) / "document.txt"
        txt_path.write_text("Hello world")
        with pytest.raises(UnsupportedDocument, match="Unsupported file type"):
            list(document_pages(txt_path))


def test_pdf_page_count_and_render():
    with tempfile.TemporaryDirectory() as tmp_dir:
        pdf_path = Path(tmp_dir) / "test.pdf"
        pdf_path.write_bytes(MINIMAL_PDF_BYTES)

        count = pdf_page_count(pdf_path)
        assert count == 1
        assert page_total(pdf_path) == 1

        rendered = list(render_pdf_pages(pdf_path, max_pages=1, scale=1.0))
        assert len(rendered) == 1
        p1_no, p1_img = rendered[0]
        assert p1_no == 1
        assert isinstance(p1_img, Image.Image)
        assert p1_img.mode == "RGB"

        # Test document_pages generator with PDF
        doc_pages = list(document_pages(pdf_path, max_pages=1))
        assert len(doc_pages) == 1
        assert doc_pages[0][0] == 1


def test_pdf_no_pages_error():
    with tempfile.TemporaryDirectory() as tmp_dir:
        pdf_path = Path(tmp_dir) / "test.pdf"
        pdf_path.write_bytes(MINIMAL_PDF_BYTES)

        with pytest.raises(UnsupportedDocument, match="no renderable pages"):
            list(render_pdf_pages(pdf_path, max_pages=0))
