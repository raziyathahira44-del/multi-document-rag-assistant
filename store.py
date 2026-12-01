"""Shared ChromaDB vector store (cosine distance, persisted to disk)."""
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

import config


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=config.COLLECTION,
        embedding_function=OllamaEmbeddings(model=config.EMBED_MODEL),
        persist_directory=str(config.CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )
