"""Test setup.

The unit tests check this project's own logic (refusal guards, citations, chunk ids, OCR
fallback), so they must not need Ollama, ChromaDB or PyMuPDF. Any library that is not
installed is replaced by a small stand-in module before the app code is imported.
"""
import importlib.util
import os
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Keep test runs from creating data/ folders inside the project.
_tmp = Path(tempfile.mkdtemp(prefix="rag-tests-"))
os.environ.setdefault("UPLOAD_DIR", str(_tmp / "uploads"))
os.environ.setdefault("CHROMA_DIR", str(_tmp / "chroma"))


def _installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _module(name: str, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module
    return module


class _Unavailable:
    """Stands in for a client that needs a running service."""

    def __init__(self, *args, **kwargs):
        raise RuntimeError(f"{type(self).__name__} is not available in tests")


if not _installed("langchain_core"):
    class Document:
        def __init__(self, page_content: str, metadata: dict | None = None):
            self.page_content = page_content
            self.metadata = metadata or {}

    _module("langchain_core")
    _module("langchain_core.documents", Document=Document)

if not _installed("langchain_text_splitters"):
    class RecursiveCharacterTextSplitter:
        """Simplified splitter: fixed-size windows with overlap, metadata copied per chunk."""

        def __init__(self, chunk_size: int, chunk_overlap: int):
            self.size, self.step = chunk_size, chunk_size - chunk_overlap

        def split_documents(self, docs):
            Document = sys.modules["langchain_core.documents"].Document
            out = []
            for doc in docs:
                text = doc.page_content
                for start in range(0, max(len(text) - (self.size - self.step), 1), self.step):
                    out.append(Document(text[start:start + self.size], dict(doc.metadata)))
            return out

    _module("langchain_text_splitters", RecursiveCharacterTextSplitter=RecursiveCharacterTextSplitter)

if not _installed("langchain_ollama"):
    _module("langchain_ollama", ChatOllama=type("ChatOllama", (_Unavailable,), {}),
            OllamaEmbeddings=type("OllamaEmbeddings", (_Unavailable,), {}))

if not _installed("langchain_chroma"):
    _module("langchain_chroma", Chroma=type("Chroma", (_Unavailable,), {}))

if not _installed("fitz"):
    _module("fitz", open=lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("PyMuPDF is not available in tests")))
