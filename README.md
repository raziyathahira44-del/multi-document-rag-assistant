# Multi-Document RAG Assistant with Source Citations

[![tests](https://github.com/raziyathahira44-del/multi-document-rag-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/raziyathahira44-del/multi-document-rag-assistant/actions/workflows/tests.yml)

Ask questions across several PDFs — including **scanned** PDFs — and get answers grounded only in those documents, with the **file name and page number** for every claim. Runs fully locally with Ollama. Supports English, Tamil and Malayalam documents.

![Answer with a numbered citation and the source passage (file, page, extraction method)](docs/answer-with-citations.png)

![A question the documents can't answer is refused instead of guessed](docs/refusal-not-found.png)

## Architecture

```mermaid
flowchart LR
    A[PDF upload] --> B[PyMuPDF text extraction]
    B -- page has no text layer --> C[Tesseract OCR fallback]
    B --> D[RecursiveCharacterTextSplitter]
    C --> D
    D --> E[bge-m3 embeddings via Ollama]
    E --> F[(ChromaDB, cosine)]
    Q[Question] --> G[Top-k retrieval]
    F --> G
    G -- best relevance below threshold --> N[Not found in documents]
    G --> H[Ollama LLM, strict prompt, numbered citations]
    H --> I[Answer + file/page sources]
```

**Design decisions**
- **Two-stage refusal:** if retrieval relevance is too low, the LLM is never called; if the LLM finds no answer in the passages, it returns `NOT_FOUND`. This reduces hallucinated answers.
- **OCR fallback per page:** a page with almost no extractable text is rendered at 300 DPI and passed to Tesseract, so scanned documents work too.
- **Stable chunk ids** (`file::page::chunk`): re-uploading a file updates it instead of duplicating it.
- **Multilingual embeddings (bge-m3):** questions and documents in Tamil/Malayalam/English share one vector space.

## Setup (macOS, Apple Silicon)

```bash
# 1. Ollama (or download the app from ollama.com)
brew install ollama
ollama serve            # leave running in its own terminal
ollama pull qwen2.5:7b  # answer model
ollama pull bge-m3      # embedding model

# 2. Tesseract for scanned PDFs (optional)
brew install tesseract tesseract-lang

# 3. Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Model choice:** a 7B/8B model runs comfortably on a 16 GB M-series Mac. With 24 GB+ you can try a larger model: `export LLM_MODEL=<model>`. For quicker but weaker answers, use a 3B model.

## Run

```bash
uvicorn app:app --reload        # API at http://localhost:8000  (docs at /docs)
streamlit run ui.py             # UI at http://localhost:8501   (second terminal)
```

Command-line alternative:
```bash
python ingest.py docs/a.pdf docs/b.pdf
python rag.py "What is the attendance requirement?"
```

For Tamil/Malayalam scanned PDFs: `export OCR_LANGS=eng+tam+mal` before starting.

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | – | models in use |
| POST | `/upload` | multipart `files` (PDFs) | pages, OCR pages, chunks per file |
| POST | `/ask` | `{"question": "..."}` | `answer`, `found`, `sources[]` (file, page, relevance, text) |

## Evaluation

`sample_docs/` holds three sample PDFs about a fictional college and library, built to exercise each part of the pipeline:

| File | Type | Pages |
|---|---|---|
| `greenfield_student_handbook.pdf` | English, normal text layer | 7 |
| `greenfield_hostel_circular_scanned.pdf` | English, **scanned** (image only, needs OCR) | 2 |
| `thendral_library_rules_tamil_scanned.pdf` | **Tamil**, scanned (needs Tamil OCR) | 3 |

`eval/questions.csv` has 28 answerable questions (two asked in Tamil) with the file and page that hold each answer, plus 5 questions the documents **cannot** answer.

```bash
export OCR_LANGS=eng+tam           # Tamil OCR for the library rules
python ingest.py sample_docs/*.pdf
python eval.py
```

To evaluate your own PDFs, replace the rows in `eval/questions.csv` (leave file/page empty for questions that should be refused).

Results with `qwen2.5:7b` + `bge-m3` embeddings, `TOP_K=3`, on a MacBook Air (Apple Silicon):

| Metric | Result |
|---|---|
| Retrieval hit rate@3 (right file **and** page in the top 3) | **100% (28/28)** |
| Answer accuracy (all expected facts in the answer) | **86% (24/28)** |
| Refusal accuracy (5 questions the documents can't answer) | **100% (5/5)** |
| Avg latency | **1.6 s** per question |

Retrieval found the right page for every question, including those on the scanned English and Tamil pages and the two questions asked in Tamil.

**Failures (4/28) and what was learned:**
- **Tamil OCR quality (3 questions).** The right scanned Tamil page was retrieved each time, but the model judged the OCR text too noisy to answer from. Questions on the other Tamil pages passed. Next step: higher-DPI rendering or image clean-up before Tesseract.
- **A refusal-detection bug (1 question).** The model replied `[1] NOT_FOUND`, and the app only recognised `NOT_FOUND` at the start of a reply, so the raw text reached the user. Fixed after this run: leading citation markers are now stripped before the check (covered by unit tests).

Tune `CHUNK_SIZE`, `TOP_K` and `MIN_RELEVANCE` against these numbers, and record what changed.

## Tests
Unit tests cover both refusal guards (low retrieval relevance skips the LLM; a `NOT_FOUND` reply is turned into a refusal), the numbered citation prompt, the OCR fallback for scanned pages and the stable `file::page::chunk` ids. Retrieval, the LLM and PyMuPDF are replaced by fakes, so the tests run without Ollama, ChromaDB or real PDFs. They run on every push via GitHub Actions.
```bash
pip install pytest
pytest -v
```

## Limitations
- Answer accuracy in `eval.py` is keyword-based; spot-check answers manually.
- Tables and multi-column layouts may extract out of order.
- OCR quality depends on scan quality and installed Tesseract language packs.

## License
MIT — see [LICENSE](LICENSE).
