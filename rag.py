"""Retrieve top chunks, refuse when nothing relevant, answer with numbered citations."""
import re

from langchain_ollama import ChatOllama

import config
from store import get_vectorstore

NOT_FOUND = "I couldn't find this in the uploaded documents."

SYSTEM_PROMPT = """You answer questions using ONLY the numbered context passages provided.
Rules:
- Use only facts stated in the passages. Do not use outside knowledge.
- After each sentence, cite the passage(s) it came from like [1] or [2][3].
- If the passages do not contain the answer, reply with exactly: NOT_FOUND
- Answer in the same language as the question. Be concise."""


def _is_not_found(reply: str) -> bool:
    without_citations = re.sub(r"^(\s*\[\d+\])+\s*", "", reply)
    return without_citations.upper().startswith("NOT_FOUND")


def retrieve(question: str, k: int = config.TOP_K):
    """Return [(Document, relevance 0..1)], best first."""
    return get_vectorstore().similarity_search_with_relevance_scores(question, k=k)


def answer(question: str) -> dict:
    hits = retrieve(question)
    sources = [
        {
            "id": i + 1,
            "file": doc.metadata.get("source"),
            "page": doc.metadata.get("page"),
            "method": doc.metadata.get("method"),
            "relevance": round(score, 3),
            "text": doc.page_content,
        }
        for i, (doc, score) in enumerate(hits)
    ]

    # Guard 1: retrieval found nothing relevant enough -> don't ask the LLM at all
    if not hits or hits[0][1] < config.MIN_RELEVANCE:
        return {"answer": NOT_FOUND, "found": False, "sources": sources}

    context = "\n\n".join(
        f"[{s['id']}] ({s['file']}, page {s['page']})\n{s['text']}" for s in sources
    )
    llm = ChatOllama(model=config.LLM_MODEL, temperature=0)
    reply = llm.invoke([
        ("system", SYSTEM_PROMPT),
        ("human", f"Context:\n{context}\n\nQuestion: {question}"),
    ]).content.strip()

    # Guard 2: the model itself says the answer isn't in the passages. Models sometimes put a
    # citation first ("[1] NOT_FOUND"), so strip leading citation markers before checking.
    if _is_not_found(reply):
        return {"answer": NOT_FOUND, "found": False, "sources": sources}
    return {"answer": reply, "found": True, "sources": sources}


if __name__ == "__main__":
    import sys
    result = answer(" ".join(sys.argv[1:]) or "What is this document about?")
    print(result["answer"])
    for s in result["sources"]:
        print(f"  [{s['id']}] {s['file']} p.{s['page']} (relevance {s['relevance']})")
