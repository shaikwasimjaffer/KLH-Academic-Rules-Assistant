# RAG Hackathon: Academic Rules Assistant

**GENesis AI 1.0 Hackathon** · Live Web Portal & Grounded RAG System for **KL Deemed to be University (Y25 B.Tech. Artificial Intelligence and Data Science)**

---

## Problem Statement

Students often struggle to find a specific rule about attendance, grading, registration, or examinations inside a long academic regulations document. This project delivers a **working web portal with a RAG-powered chatbot** that answers plain-English questions strictly from the sole authorized knowledge source: **`KLH_Document.pdf`** (28 pages).

---

## What Our Solution Does

1. **Reads the entire document including tables & image tables (`ingest.py`):**
   - Parses all 28 pages of `KLH_Document.pdf` using **PyMuPDF** + **pdfplumber**.
   - Detects chapter (`#00008b`) and section (`#ff4500`) headings automatically in reading order so every chunk carries an exact section name.
   - Records **both** printed document page numbers (`page`) and 1-indexed PDF page numbers (`pdf_page`) to handle the document's `+1` page offset.
   - Keeps multi-column tables intact as Markdown (header repeated if split).
   - Automatically transcribes embedded **raster-image tables** (including the **Absolute Grading** and **Relative Grading** tables on printed p. 16 / PDF p. 15) into Markdown using **Gemini Vision** (`gemini-3.5-flash-lite`).
   - Splits prose into overlapping chunks and stores **77 chunks** (`72` text, `5` table) in a hybrid searchable index (`data/chunks.json`, `data/embeddings.npy`, `data/bm25_tokens.json`).
2. **Plain-English web portal (`server.py` + `static/index.html`):**
   - Interactive KLH-branded **Knowledge Atrium** UI with color-coded academic clusters, frosted-glass prompt bar, quick-question chips, and smooth transition into the Reading Room chat view.
3. **Automatic hybrid retrieval + LLM generation (`retriever.py` + `rag.py`):**
   - Combines **dense semantic search** (`gemini-embedding-001`, 3072-d cosine similarity) with **BM25 keyword search** via **Reciprocal Rank Fusion (RRF, `k=60`, `top_k=10`)** — zero manual searching or copy-pasting.
4. **Strict grounding & verified citations:**
   - Generates structured JSON (`answer`, `in_scope`, `citations`) at `temperature=0.0`.
   - A **programmatic citation verifier** snaps and deduplicates every citation against actual retrieved chunk metadata (`section`, `page`, `pdf_page`) and links directly to `/pdf#page=<pdf_page>`.
5. **Two-layer out-of-scope abstention:**
   - **Layer 1 (Fast-Reject Gate, `MIN_DENSE_SCORE=0.64`):** Catches clearly unrelated queries in `~0.5s` without calling the LLM.
   - **Layer 2 (Grounded Prompt):** Returns *"This information is not available in the provided KLH regulations document."* with zero citations whenever passages do not cover a question.
6. **Answers all 10 handout test queries + unseen judge questions:**
   - Verified with **zero hard-coded answers** via `python eval.py`.

---

## Rules Compliance

- **Allowed stack:** Python, FastAPI, PyMuPDF, pdfplumber, numpy, `rank-bm25`, Google Gemini API (`gemini-embedding-001` & `gemini-3.5-flash-lite`).
- **No hard-coded or pre-written answers:** Every query runs live through retrieval, generation, and citation verification.
- **Unseen questions supported:** Tested across all 10 handout queries, 6 unseen paraphrases/curveballs, 6 random cross-PDF sections, 4 long multi-clause queries, and 6 out-of-scope traps (**32/32 passed**).

---

## Deliverables

- **Working Web Portal (Live Demo):** Run `uvicorn server:app --port 8001` and open `http://127.0.0.1:8001`
- **Source Code with Setup Instructions:** This repository ([KLH-Academic-Rules-Assistant](https://github.com/shaikwasimjaffer/KLH-Academic-Rules-Assistant))
- **One-Page Design Note:** [`DESIGN_NOTE.md`](DESIGN_NOTE.md) (chunking, retrieval, and prompt design)

---

## Evaluation Alignment (100 Marks)

| Criterion | Marks | How This Project Delivers It |
| :--- | :---: | :--- |
| Correct and complete answers to the 10 test queries | **40** | Table + Vision OCR extraction, hybrid RRF (`top_k=10`), `max_output_tokens=4096` with recovery fallback |
| Correct source citations | **20** | Dual `page` / `pdf_page` tracking, color-based section extraction, programmatic citation verifier & deduplicator |
| Unseen and out-of-scope questions | **15** | Calibrated `MIN_DENSE_SCORE=0.64` fast-reject gate + strict grounded prompt (`temperature=0.0`) |
| Portal usability | **15** | Full-screen University Knowledge Atrium UI, clickable `Open PDF ↗` links, timing telemetry, Copy/Clear controls |
| Code quality and explanation | **10** | Modular pipeline, `.env`-based secrets management, automated `eval.py`, concise `DESIGN_NOTE.md` |
| **Total** | **100** | **Verified via `eval.py` (21/21 automated checks + extra cross-PDF audit)** |

---

## Test Queries Verification (Handout 1–10)

All 10 queries are evaluated dynamically via `python eval.py` (no hard-coding):

| No. | Test Query | Verified Cited Section(s) & Page(s) |
| :---: | :--- | :--- |
| 1 | Minimum attendance for course promotion & semester-end exam | *Attendance requirements leading to promotion* (p. 12 / PDF p. 11) |
| 2 | 78% attendance (medical emergency): exam eligibility, procedure & marks | *Attendance requirements leading to promotion* & *Attendance-based marks* (p. 12 / PDF p. 11) |
| 3 | College of Engineering Sem-In / Sem-End split & pass requirements | *Assessment & Evaluation* (p. 13 / PDF p. 12) |
| 4 | Absolute grading grade/point for 72% & when relative grading applies | *Grading Process* (p. 16 / PDF p. 15) — Vision-OCR table |
| 5 | First Class with Distinction conditions & supplementary exam effect | *Award of Class* (p. 11 / PDF p. 10) & *Supplementary* (p. 18 / PDF p. 17) |
| 6 | Betterment exam eligibility & Honors degree effect | *Betterment* (p. 17 / PDF p. 16) |
| 7 | Max credits in regular semester vs. summer term | *Registration Process* (pp. 6–7 / PDF pp. 5–6) |
| 8 | Minor degree vs. Double Major additional credits | *Academic Flexibilities* (p. 5 / PDF p. 4) |
| 9 | Penalties for copying & impersonation in an examination | *Malpractice penalty policy* (p. 22 / PDF p. 21) |
| 10 | Branch change eligibility & effective semester | *Branch Transfer* (p. 11 / PDF p. 10) |

---

## Setup Instructions

### 1. Prerequisites
- Python **3.10+** (tested on Python 3.14, Windows)
- A **Google Gemini API key**

### 2. Clone & Install Dependencies
```bash
git clone https://github.com/shaikwasimjaffer/KLH-Academic-Rules-Assistant.git
cd KLH-Academic-Rules-Assistant
pip install -r requirements.txt
```

### 3. Configure Environment
```bash
copy .env.example .env
```
Add your key to `.env` (never commit `.env`):
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_EMBED_MODEL=gemini-embedding-001
GEMINI_CHAT_MODEL=gemini-3.5-flash-lite
PDF_PATH=KLH_Document.pdf
```

### 4. Build the Searchable Index (One-Time)
```bash
python ingest.py
```
*(Optional inspection without API calls: `python ingest.py --skip-embed`)*

### 5. Run the Live Web Portal
```bash
python -m uvicorn server:app --host 127.0.0.1 --port 8001
```
Open **http://127.0.0.1:8001** in your browser.

### 6. Run CLI Test & Automated Evaluation
```bash
python rag.py "Under absolute grading, what letter grade and grade point does 72% get?"
python eval.py
```

---

## Project Structure

```text
├── KLH_Document.pdf     # Sole knowledge source (28 pages)
├── config.py            # Central settings, models, thresholds & paths
├── ingest.py            # PDF, heading, table & Gemini Vision OCR ingestion
├── retriever.py         # Hybrid dense cosine + BM25 + RRF retriever (LRU cached)
├── rag.py               # Grounded Gemini RAG engine, gate, citation verifier & CLI
├── server.py            # FastAPI backend (/api/ask, /api/health, /pdf, static UI)
├── eval.py              # Automated 21-query evaluation suite
├── static/
│   ├── index.html       # Full-screen KLH Knowledge Atrium web portal
│   ├── klh-logo.jpg     # University seal
│   └── klh-bot.png      # Assistant avatar
├── requirements.txt
├── .env.example
├── DESIGN_NOTE.md       # One-page chunking, retrieval & prompt design note
└── README.md
```
