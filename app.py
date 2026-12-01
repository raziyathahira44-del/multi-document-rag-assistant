"""FastAPI service.  Run:  uvicorn app:app --reload"""
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

import config
from ingest import ingest_pdf
from rag import answer

app = FastAPI(title="Multi-Document RAG Assistant")


class Question(BaseModel):
    question: str


@app.get("/health")
def health():
    return {"status": "ok", "llm": config.LLM_MODEL, "embeddings": config.EMBED_MODEL}


@app.post("/upload")
async def upload(files: list[UploadFile] = File(...)):
    results = []
    for f in files:
        if not f.filename.lower().endswith(".pdf"):
            raise HTTPException(400, f"{f.filename} is not a PDF")
        path = config.UPLOAD_DIR / Path(f.filename).name   # strip any directory parts
        path.write_bytes(await f.read())
        results.append(ingest_pdf(path))
    return {"ingested": results}


@app.post("/ask")
def ask(q: Question):
    if not q.question.strip():
        raise HTTPException(400, "Question is empty")
    return answer(q.question)
