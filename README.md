# KLH Academic Rules Assistant (RAG Hackathon)

A Retrieval-Augmented Generation (RAG) web portal that answers plain-English questions about **KL Deemed to be University — Y25 B.Tech. Artificial Intelligence and Data Science** academic regulations strictly from `KLH_Document.pdf`, with exact **section name** and **page number** citations and clean abstention for out-of-scope questions.

---

## Architecture Overview

1. **Ingestion (`ingest.py`)**
   - Parses `KLH_Document.pdf` (28 pages) page-by-page using **PyMuPDF** + **pdfplumber**.
   - Detects chapter (`#00008b`) and section (`#ff4500`) headings so every chunk carries an exact section name.
   - Records **both** the printed document page (`page`) and 1-indexed PDF page (`pdf_page`) to handle the document's `+1` page offset.
   - Extracts multi-column tables intact as Markdown (splitting along row boundaries only if oversized, while repeating headers).
   - Transcribes embedded **raster-image tables** (e.g., the Absolute and Relative Grading tables on printed p. 16 / PDF p. 15) into Markdown using **Gemini Vision** (`gemini-3.5-flash-lite`).
   - Splits prose into overlapping chunks and builds:
     - `data/chunks.json` — text & table chunks with metadata
     - `data/embeddings.npy` — L2-normalized Gemini embeddings (`gemini-embedding-001`, 3072-d)
     - `data/bm25_tokens.json` — tokenized corpus for BM25 keyword search

2. **Hybrid Retrieval (`retriever.py`)**
   - Combines **dense cosine similarity** (Gemini embeddings) with **BM25 keyword search** (`rank-bm25`) using **Reciprocal Rank Fusion (RRF)**.
   - Retrieves `top_k=10` chunks so multi-part questions (e.g., attendance waiver + marks, grading + relative grading threshold, copying + impersonation) get complete coverage.

3. **Grounded Generation (`rag.py`)**
   - Uses **`gemini-3.5-flash-lite`** at `temperature=0.0` with **strict grounding instructions** and **Pydantic structured JSON output** (`answer`, `in_scope`, `citations`).
   - Never uses outside knowledge. If passages do not answer the question, returns `"This information is not available in the provided KLH regulations document."` with zero citations.

4. **Web Portal (`server.py` + `static/index.html`)**
   - FastAPI backend serving both `/api/ask`, `/api/health`, and the KLH-branded chat UI.
   - Displays grounded vs. out-of-scope badges, quick-question chips, and expandable citation cards showing section name, page number, and verbatim excerpt.

---

## Setup Instructions

### 1. Prerequisites
- Python **3.10+** (tested on Python 3.14, Windows)
- A **Google Gemini API key**

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment
Copy `.env.example` to `.env` and add your API key:
```bash
copy .env.example .env
```
Edit `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_EMBED_MODEL=gemini-embedding-001
GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
PDF_PATH=KLH_Document.pdf
```

### 4. Build the Searchable Index (One-Time)
Make sure `KLH_Document.pdf` is in the project root, then run:
```bash
python ingest.py
```
To inspect extracted chunks without calling the Gemini API:
```bash
python ingest.py --skip-embed
```

### 5. Run the Web Portal
```bash
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in your browser. *(If port 8000 is busy, use `--port 8001`.)*

---

## CLI & Evaluation

- **Ask a single question from the terminal:**
  ```bash
  python rag.py "Under absolute grading, what letter grade and grade point does 72% get?"
  ```
- **Run the automated evaluation suite (10 official queries + out-of-scope traps + unseen paraphrases):**
  ```bash
  python eval.py
  ```
  Saves the full JSON report to `data/eval_report.json`.

---

## Project Structure

```text
├── KLH_Document.pdf     # Sole knowledge source (28 pages)
├── config.py            # Central configuration and paths
├── ingest.py            # PDF, heading, table & Gemini Vision OCR ingestion
├── retriever.py         # Hybrid dense + BM25 + RRF retriever
├── rag.py               # Grounded Gemini RAG engine + CLI
├── server.py            # FastAPI server for API + static UI
├── eval.py              # Automated 16-query evaluation script
├── static/
│   └── index.html       # KLH-branded web portal UI
├── data/                # Generated index (chunks, embeddings, BM25 tokens, eval report)
├── requirements.txt
├── .env.example
├── DESIGN_NOTE.md       # One-page technical note on chunking, retrieval & prompting
└── README.md
```
