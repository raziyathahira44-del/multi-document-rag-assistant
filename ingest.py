"""PDF -> page text (with OCR fallback) -> chunks -> ChromaDB.

Usage:  python ingest.py path/to/a.pdf path/to/b.pdf
"""
import io
import sys
from pathlib import Path

import fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from store import get_vectorstore


def _ocr_page(page) -> str:
    """Render the page to an image and run Tesseract on it."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""
    pix = page.get_pixmap(dpi=300)
    image = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(image, lang=config.OCR_LANGS)


def extract_pages(pdf_path: Path) -> list[Document]:
    """One Document per page, keeping filename, page number and extraction method."""
    pages = []
    with fitz.open(pdf_path) as pdf:
        for index, page in enumerate(pdf):
            text = page.get_text("text")
            method = "text"
            if len(text.strip()) < config.MIN_TEXT_CHARS and config.OCR_ENABLED:
                text = _ocr_page(page)
                method = "ocr"
            if text.strip():
                pages.append(Document(
                    page_content=text,
                    metadata={"source": pdf_path.name, "page": index + 1, "method": method},
                ))
    return pages


def ingest_pdf(pdf_path: Path) -> dict:
    pages = extract_pages(pdf_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(pages)
    # Stable ids so re-ingesting the same file overwrites instead of duplicating
    ids, counters = [], {}
    for chunk in chunks:
        key = (chunk.metadata["source"], chunk.metadata["page"])
        counters[key] = counters.get(key, 0) + 1
        ids.append(f"{key[0]}::p{key[1]}::c{counters[key]}")
    if chunks:
        get_vectorstore().add_documents(chunks, ids=ids)
    return {
        "file": pdf_path.name,
        "pages": len(pages),
        "ocr_pages": sum(1 for p in pages if p.metadata["method"] == "ocr"),
        "chunks": len(chunks),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python ingest.py file1.pdf [file2.pdf ...]")
    for arg in sys.argv[1:]:
        print(ingest_pdf(Path(arg)))
