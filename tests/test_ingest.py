"""PDF page extraction (with OCR fallback) and stable chunk ids, without real PDFs or Chroma."""
import re
from pathlib import Path

import pytest

import config
import ingest


class FakePage:
    def __init__(self, text):
        self.text = text

    def get_text(self, kind):
        assert kind == "text"
        return self.text


class FakePDF(list):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def fake_pdf(monkeypatch):
    """Make fitz.open return pages with the given texts."""
    pages = []
    monkeypatch.setattr(ingest.fitz, "open", lambda path: FakePDF(FakePage(t) for t in pages), raising=False)
    monkeypatch.setattr(config, "MIN_TEXT_CHARS", 40)
    return pages


@pytest.fixture
def fake_store(monkeypatch):
    """Capture what would be written to ChromaDB."""
    saved = {}

    class Store:
        def add_documents(self, docs, ids):
            saved["docs"], saved["ids"] = docs, ids

    monkeypatch.setattr(ingest, "get_vectorstore", lambda: Store())
    return saved


TEXT_PAGE = "This page has a normal text layer with plenty of extractable words. " * 2


def test_extract_pages_keeps_file_and_page_numbers(fake_pdf, monkeypatch):
    monkeypatch.setattr(config, "OCR_ENABLED", False)
    fake_pdf += [TEXT_PAGE, TEXT_PAGE]

    pages = ingest.extract_pages(Path("docs/annual.pdf"))

    assert [p.metadata for p in pages] == [
        {"source": "annual.pdf", "page": 1, "method": "text"},
        {"source": "annual.pdf", "page": 2, "method": "text"},
    ]


def test_scanned_page_uses_ocr(fake_pdf, monkeypatch):
    monkeypatch.setattr(config, "OCR_ENABLED", True)
    monkeypatch.setattr(ingest, "_ocr_page", lambda page: "Text recovered by OCR from a scanned page.")
    fake_pdf += [TEXT_PAGE, "  "]

    pages = ingest.extract_pages(Path("mixed.pdf"))

    assert [p.metadata["method"] for p in pages] == ["text", "ocr"]
    assert pages[1].page_content.startswith("Text recovered by OCR")


def test_empty_page_is_skipped_when_ocr_disabled(fake_pdf, monkeypatch):
    monkeypatch.setattr(config, "OCR_ENABLED", False)
    fake_pdf += ["", TEXT_PAGE]

    pages = ingest.extract_pages(Path("x.pdf"))

    assert [p.metadata["page"] for p in pages] == [2]


def test_chunk_ids_are_stable_and_unique(fake_pdf, fake_store, monkeypatch):
    monkeypatch.setattr(config, "OCR_ENABLED", False)
    monkeypatch.setattr(config, "CHUNK_SIZE", 200)
    monkeypatch.setattr(config, "CHUNK_OVERLAP", 20)
    long_page = " ".join(f"word{i}" for i in range(300))     # several chunks
    fake_pdf += [long_page, TEXT_PAGE]

    summary = ingest.ingest_pdf(Path("guide.pdf"))
    ids = fake_store["ids"]

    assert len(ids) == len(set(ids)) == summary["chunks"]
    assert all(re.fullmatch(r"guide\.pdf::p\d+::c\d+", i) for i in ids)
    page1 = [i for i in ids if "::p1::" in i]
    assert len(page1) > 1
    assert page1 == [f"guide.pdf::p1::c{n}" for n in range(1, len(page1) + 1)]
    assert [i for i in ids if "::p2::" in i] == ["guide.pdf::p2::c1"]


def test_reingesting_same_file_gives_same_ids(fake_pdf, fake_store, monkeypatch):
    monkeypatch.setattr(config, "OCR_ENABLED", False)
    fake_pdf += [TEXT_PAGE]

    ingest.ingest_pdf(Path("same.pdf"))
    first = list(fake_store["ids"])
    ingest.ingest_pdf(Path("same.pdf"))

    assert fake_store["ids"] == first


def test_summary_counts_ocr_pages(fake_pdf, fake_store, monkeypatch):
    monkeypatch.setattr(config, "OCR_ENABLED", True)
    monkeypatch.setattr(ingest, "_ocr_page", lambda page: "OCR text that is long enough to keep.")
    fake_pdf += [TEXT_PAGE, ""]

    summary = ingest.ingest_pdf(Path("scan.pdf"))

    assert summary["file"] == "scan.pdf"
    assert summary["pages"] == 2
    assert summary["ocr_pages"] == 1
