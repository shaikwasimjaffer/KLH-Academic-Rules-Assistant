# Design Note: KLH Academic Rules Assistant (RAG)

## 1. Objective
Answer plain-English student questions strictly from `KLH_Document.pdf` (KL Deemed to be University, Y25 B.Tech. AI & DS regulations — 28 pages) with exact **section name + page number** citations and reliable abstention when the document does not cover a question.

---

## 2. Chunking & Document Parsing Design
Standard PDF text splitters fail on academic regulations for three reasons: broken tables, missing headings, and offset page numbers. Our ingestion pipeline (`ingest.py`) addresses all three:

- **Exact Section Tracking:** Font-color inspection revealed that the PDF consistently styles chapter headings in dark blue (`#00008b`) and section headings in orange-red (`#ff4500`, 42 distinct headings). We walk text and table events in **reading order** (top-to-bottom by Y-coordinate) so every prose chunk and table inherits the exact heading immediately above it.
- **Dual Page Metadata (`page` + `pdf_page`):** Printed page headers are offset by `+1` relative to PDF page indices (e.g., PDF p. 15 is printed p. 16). We parse the printed page number from the header strip and store both so citations are unambiguous and verifiable.
- **Intact Table Extraction + Vision OCR:**
  - Native multi-column tables are extracted with **pdfplumber** and stored as intact Markdown tables (never split mid-row; oversized tables repeat the column header row across parts). Merged intro-banner rows are lifted above the real column headers.
  - Auditing the PDF revealed that the **Absolute Grading** and **Relative Grading** tables on printed p. 16 (PDF p. 15) and one diagram on printed p. 5 (PDF p. 4) are **embedded raster images**. `ingest.py` detects large images (`≥150×100 px`) and transcribes them verbatim into Markdown tables using **Gemini Vision** (`gemini-3.5-flash-lite`), preserving symbols such as `μ` and `σ`.
- **Overlapping Prose Chunking:** Body text is split on paragraph/sentence boundaries (`target=1800 chars`, `max=2400 chars`, `overlap=300 chars`) and prefixed with `[Section | Page | Type]` context before embedding.
- **Result:** **77 clean chunks** (`72` text, `5` table) indexed with **3072-d** `gemini-embedding-001` vectors and BM25 tokens.

---

## 3. Retrieval Design
We use **Hybrid Search with Reciprocal Rank Fusion (RRF)** (`retriever.py`):

- **Dense Semantic Search:** Cosine similarity over L2-normalized `gemini-embedding-001` vectors captures paraphrased questions (e.g., *"copying from unauthorised material"* ↔ *Clause 1/2 malpractice*).
- **BM25 Keyword Search:** Exact lexical matching preserves high precision for numeric and policy-specific tokens (`72%`, `78%`, `impersonation`, `Minor`, `Double Major`, `betterment`).
- **RRF Fusion (`k=60`, `top_k=10`):** Rankings from the top-20 dense and top-20 BM25 pools are fused via `1/(60 + rank_dense) + 1/(60 + rank_bm25)`. Setting `top_k=10` ensures multi-part test queries (such as medical condonation + procedure + attendance marks) retrieve all required clauses together in one pass.

---

## 4. Prompting, Citations & Abstention Design
Generation (`rag.py`) enforces strict faithfulness through three layers:

1. **Deterministic System Prompt (`temperature=0.0`):** Restricts the model (`gemini-3.5-flash-lite`) strictly to facts explicitly present in the supplied passages, forbids outside knowledge or speculation, and requires addressing every sub-part of multi-part questions.
2. **Structured JSON Schema (Pydantic):** Every response returns `{ answer, in_scope, citations[{ section, page, pdf_page, excerpt }] }`. Section names and page numbers must be copied verbatim from the passage headers, and each citation includes a short supporting quote or table row.
3. **Two-Layer Abstention & Programmatic Citation Verification:**
   - **Fast-Reject Retrieval Gate (`MIN_DENSE_SCORE=0.64`):** Empirical calibration showed in-scope queries score `0.696–0.807` while out-of-scope traps score `0.473–0.625`. Queries below `0.64` return *"This information is not available in the provided KLH regulations document."* immediately without calling the LLM—saving ~4s and API quota.
   - **LLM + Metadata Verification:** For borderline/in-scope queries, the model enforces strict grounding, and a post-processor verifies every citation against the actual retrieved chunk metadata (`section`, `page`, `pdf_page`) and deduplicates entries so zero fabricated citations can leak into the UI.
