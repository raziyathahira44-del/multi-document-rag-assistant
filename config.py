"""Central settings. Override any of these with environment variables."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Models (pulled with `ollama pull <name>`)
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")          # 16 GB Mac: 7B/8B models run well
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")          # multilingual: English + Tamil + Malayalam

# Storage
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", BASE_DIR / "data" / "uploads"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", BASE_DIR / "data" / "chroma"))
COLLECTION = os.getenv("COLLECTION", "documents")

# Chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))

# Retrieval
TOP_K = int(os.getenv("TOP_K", "3"))
# Cosine relevance (0..1). Below this for the best chunk -> answer "not found".
# Tune it with eval.py instead of guessing.
MIN_RELEVANCE = float(os.getenv("MIN_RELEVANCE", "0.35"))

# OCR fallback for scanned pages (needs Tesseract installed)
OCR_ENABLED = os.getenv("OCR_ENABLED", "1") == "1"
OCR_LANGS = os.getenv("OCR_LANGS", "eng")                 # e.g. "eng+tam+mal"
MIN_TEXT_CHARS = int(os.getenv("MIN_TEXT_CHARS", "40"))   # fewer chars than this -> treat page as scanned

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
