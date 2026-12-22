"""Step 1: Document Ingestion Pipeline for KLH_Document.pdf.

Reads the PDF page by page, strips running headers/footers while capturing the
printed document page number, detects chapter (#00008b) and section (#ff4500)
headings, extracts structured tables intact as Markdown (in reading order so
each table inherits the exact section heading directly above it), splits prose
into overlapping chunks, and builds both a Gemini dense vector index (numpy)
and a BM25 token store.

Usage:
    python ingest.py                 # full ingestion + Gemini embeddings
    python ingest.py --skip-embed    # extract & inspect chunks only (no API call)
    python ingest.py --pdf path.pdf  # override source PDF path
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pdfplumber
import pymupdf

import config

RUNNING_HEADER_PATTERNS = [
    re.compile(r"^Y25:\s*B\.Tech\.", re.I),
    re.compile(r"^Koneru Lakshmaiah Education Foundation", re.I),
]
NOISE_LINE_RE = re.compile(r"^(?:page\s+\d+(?:\s+of\s+\d+)?|\d+\s*/\s*\d+|\d+|•|-|–)$", re.I)


def tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer preserving numbers and percentages."""
    return re.findall(r"[a-z0-9]+%?", text.lower())


def clean_cell(val: Any) -> str:
    """Normalize a table cell value for Markdown output."""
    if val is None:
        return ""
    text = str(val).replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text.replace("|", "\\|")


def _is_accent_color(color_int: int) -> bool:
    """Return True for saturated non-black heading colors (e.g., #ff4500, #00008b)."""
    r = (color_int >> 16) & 255
    g = (color_int >> 8) & 255
    b = color_int & 255
    return (max(r, g, b) - min(r, g, b)) >= 40


def _is_running_header(text: str) -> bool:
    stripped = text.strip()
    return any(pat.match(stripped) for pat in RUNNING_HEADER_PATTERNS)


def _extract_printed_page_num(fitz_page: pymupdf.Page, fallback_page: int) -> int:
    """Read the printed page number from the small header strip at top of page."""
    page_dict = fitz_page.get_text("dict")
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        y0 = float(block.get("bbox", (0, 0, 0, 0))[1])
        if y0 > 80:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                txt = span.get("text", "").strip()
                sz = float(span.get("size", 10.0))
                if sz <= 8.5 and txt.isdigit():
                    return int(txt)
    return fallback_page


def table_to_markdown_chunks(
    rows: list[list[Any]],
    section: str,
    pdf_page: int,
    doc_page: int,
    table_idx: int,
    max_chars: int = config.TABLE_MAX_CHARS,
) -> list[dict[str, Any]]:
    """Convert extracted table rows into intact Markdown table chunks.

    If a table exceeds max_chars, splits along row boundaries while repeating
    the header row on every part so column meaning is preserved.
    """
    cleaned = [[clean_cell(c) for c in row] for row in rows if row]
    cleaned = [r for r in cleaned if any(cell for cell in r)]
    if len(cleaned) < 2:
        return []

    num_cols = max(len(r) for r in cleaned)
    if num_cols < 2:
        return []

    normalized = [r + [""] * (num_cols - len(r)) for r in cleaned]
    # If the first row is a merged intro banner (only 1 non-empty cell in a multi-col table),
    # emit it as context note above the actual column header row.
    banner_note = ""
    if num_cols >= 3 and sum(1 for c in normalized[0] if c) == 1 and len(normalized) >= 3:
        banner_note = next(c for c in normalized[0] if c) + "\n\n"
        normalized = normalized[1:]

    header = normalized[0]
    separator = ["---"] * num_cols
    body_rows = normalized[1:]

    def fmt_row(r: list[str]) -> str:
        return "| " + " | ".join(r) + " |"

    header_block = banner_note + fmt_row(header) + "\n" + fmt_row(separator)

    chunks: list[dict[str, Any]] = []
    current_lines: list[str] = [header_block]
    current_len = len(header_block)
    part = 1

    for row in body_rows:
        row_str = fmt_row(row)
        if current_len + len(row_str) + 1 > max_chars and len(current_lines) > 1:
            chunks.append(
                {
                    "pdf_page": pdf_page,
                    "page": doc_page,
                    "section": section,
                    "type": "table",
                    "table_index": table_idx,
                    "table_part": part,
                    "text": "\n".join(current_lines),
                }
            )
            part += 1
            current_lines = [header_block, row_str]
            current_len = len(header_block) + len(row_str) + 1
        else:
            current_lines.append(row_str)
            current_len += len(row_str) + 1

    if len(current_lines) > 1:
        chunks.append(
            {
                "pdf_page": pdf_page,
                "page": doc_page,
                "section": section,
                "type": "table",
                "table_index": table_idx,
                "table_part": part,
                "text": "\n".join(current_lines),
            }
        )

    return chunks


def _bbox_overlaps(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    pad: float = 2.0,
) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 < bx0 - pad or ax0 > bx1 + pad or ay1 < by0 - pad or ay0 > by1 + pad)


def split_text_with_overlap(
    text: str,
    target_chars: int = config.CHUNK_TARGET_CHARS,
    max_chars: int = config.CHUNK_MAX_CHARS,
    overlap_chars: int = config.CHUNK_OVERLAP_CHARS,
) -> list[str]:
    """Split text into paragraph/sentence-aware overlapping chunks."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    units: list[str] = []
    for p in paragraphs:
        if len(p) <= max_chars:
            units.append(p)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", p)
            units.extend(s.strip() for s in sentences if s.strip())

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for unit in units:
        add_len = len(unit) + (2 if current else 0)
        if current and current_len + add_len > target_chars:
            chunks.append("\n\n".join(current).strip())

            overlap_parts: list[str] = []
            ov_len = 0
            for prev in reversed(current):
                if ov_len + len(prev) > overlap_chars and overlap_parts:
                    break
                overlap_parts.insert(0, prev)
                ov_len += len(prev) + 2
            current = overlap_parts + [unit]
            current_len = sum(len(x) + 2 for x in current)
        else:
            current.append(unit)
            current_len += add_len

    if current:
        chunks.append("\n\n".join(current).strip())

    return chunks


def _is_multi_col_table(rows: list[list[Any]]) -> bool:
    """Return True if extracted rows look like a real multi-column table."""
    cleaned = [[clean_cell(c) for c in row] for row in rows if row]
    cleaned = [r for r in cleaned if any(cell for cell in r)]
    if len(cleaned) < 2:
        return False
    non_empty_cols = [sum(1 for c in r if c) for r in cleaned]
    return max(non_empty_cols) >= 2


def _transcribe_image_with_gemini(image_bytes: bytes, mime_type: str, section: str, doc_page: int) -> str:
    """Use Gemini Vision to transcribe an embedded table/diagram image into Markdown."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=config.GEMINI_API_KEY)
    prompt = (
        f"This image is from the academic regulations document section '{section}' (page {doc_page}). "
        "Transcribe ALL text, numbers, percentages, symbols (like μ, σ), rows, and columns accurately. "
        "If it is a table, output a clean Markdown table preserving every row and column verbatim. "
        "If it is a diagram or chart, describe its structure and all labels/numbers faithfully. "
        "Do NOT add outside knowledge or commentary."
    )
    resp = client.models.generate_content(
        model=config.GEMINI_CHAT_MODEL,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
        config=types.GenerateContentConfig(temperature=0.0),
    )
    return (resp.text or "").strip()


def extract_chunks(pdf_path: Path, transcribe_images: bool = True) -> list[dict[str, Any]]:
    """Extract reading-order text and table chunks with exact section and page metadata."""
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found at: {pdf_path}\n"
            f"Please place KLH_Document.pdf in the project root or set PDF_PATH in .env."
        )

    all_chunks: list[dict[str, Any]] = []
    current_section = "General"

    fitz_doc = pymupdf.open(str(pdf_path))
    with pdfplumber.open(str(pdf_path)) as plumber_pdf:
        total_pages = len(plumber_pdf.pages)
        print(f"Reading {pdf_path.name} ({total_pages} pages)...")

        for page_idx in range(total_pages):
            pdf_page = page_idx + 1
            fitz_page = fitz_doc[page_idx]
            plumber_page = plumber_pdf.pages[page_idx]
            doc_page = _extract_printed_page_num(fitz_page, fallback_page=pdf_page)

            # 1) Detect real multi-column tables and record their bounding boxes
            table_bboxes: list[tuple[float, float, float, float]] = []
            events: list[tuple[float, str, Any]] = []  # (y0, kind, payload)

            try:
                found_tables = plumber_page.find_tables()
            except Exception:
                found_tables = []

            t_counter = 0
            for tbl in found_tables:
                try:
                    rows = tbl.extract()
                except Exception:
                    continue
                if rows and _is_multi_col_table(rows):
                    t_counter += 1
                    bbox = tuple(float(v) for v in tbl.bbox)
                    table_bboxes.append(bbox)
                    events.append((bbox[1], "table", (t_counter, rows)))

            # 2) Walk text lines in reading order; extract accent headings even if inside a table wrapper
            page_dict = fitz_page.get_text("dict")
            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                bx = tuple(float(v) for v in block.get("bbox", (0, 0, 0, 0)))
                inside_table = any(_bbox_overlaps(bx, tb) for tb in table_bboxes)

                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    if not spans:
                        continue
                    ly0 = float(line.get("bbox", bx)[1])
                    line_text = "".join(s.get("text", "") for s in spans).strip()
                    if not line_text or _is_running_header(line_text) or NOISE_LINE_RE.match(line_text):
                        continue

                    max_sz = max(float(s.get("size", 10.0)) for s in spans if s.get("text", "").strip())
                    if max_sz <= 7.5 and ly0 < 80:
                        continue

                    accent_text = "".join(
                        s.get("text", "")
                        for s in spans
                        if s.get("text", "").strip() and _is_accent_color(int(s.get("color", 0)))
                    ).strip()

                    is_heading = bool(accent_text) and len(accent_text) >= 3 and len(accent_text) <= 120
                    if is_heading and accent_text == re.sub(r"\s+", " ", line_text).strip():
                        clean_heading = re.sub(r"\s+", " ", accent_text).strip(" :–-")
                        events.append((ly0, "heading", clean_heading))
                        continue

                    if not inside_table:
                        events.append((ly0, "line", line_text))

            # 3) Replay events top-to-bottom to assign accurate section headings to text & tables
            events.sort(key=lambda e: e[0])
            text_buffer: list[str] = []

            def flush_text() -> None:
                if not text_buffer:
                    return
                joined = "\n".join(text_buffer).strip()
                text_buffer.clear()
                for piece in split_text_with_overlap(joined):
                    if len(piece.strip()) < 25:
                        continue
                    all_chunks.append(
                        {
                            "pdf_page": pdf_page,
                            "page": doc_page,
                            "section": current_section,
                            "type": "text",
                            "text": piece,
                        }
                    )

            for _y0, kind, payload in events:
                if kind == "heading":
                    flush_text()
                    current_section = payload
                elif kind == "line":
                    text_buffer.append(payload)
                elif kind == "table":
                    flush_text()
                    t_idx, rows = payload
                    all_chunks.extend(
                        table_to_markdown_chunks(
                            rows=rows,
                            section=current_section,
                            pdf_page=pdf_page,
                            doc_page=doc_page,
                            table_idx=t_idx,
                        )
                    )

            flush_text()

            # 4) Extract large embedded images (e.g., grading tables stored as raster images)
            for img_idx, img in enumerate(fitz_page.get_images(full=True), start=1):
                xref, width, height = int(img[0]), int(img[2]), int(img[3])
                if width < 150 or height < 100:
                    continue
                if transcribe_images and config.GEMINI_API_KEY:
                    try:
                        img_info = fitz_doc.extract_image(xref)
                        img_bytes = img_info["image"]
                        ext = img_info.get("ext", "png").lower()
                        mime = f"image/{'jpeg' if ext in ('jpg', 'jpeg') else ext}"
                        print(f"  Transcribing image on doc p.{doc_page} (pdf p.{pdf_page}, {width}x{height})...")
                        transcribed = _transcribe_image_with_gemini(img_bytes, mime, current_section, doc_page)
                        if transcribed:
                            all_chunks.append(
                                {
                                    "pdf_page": pdf_page,
                                    "page": doc_page,
                                    "section": current_section,
                                    "type": "table",
                                    "image_index": img_idx,
                                    "text": transcribed,
                                }
                            )
                    except Exception as exc:
                        print(f"  WARNING: Failed to transcribe image on doc p.{doc_page}: {exc}")
                else:
                    print(
                        f"  NOTE: Embedded image found on doc p.{doc_page} (pdf p.{pdf_page}, {width}x{height}) "
                        f"under '{current_section}' (will be transcribed when GEMINI_API_KEY is set)."
                    )

    fitz_doc.close()

    # Assign sequential IDs and build embedding-friendly text
    for idx, ch in enumerate(all_chunks, start=1):
        ch["id"] = f"chunk_{idx:04d}"
        kind = "Table" if ch["type"] == "table" else "Text"
        ch["embed_text"] = (
            f"[Section: {ch['section']} | Page: {ch['page']} (PDF page {ch['pdf_page']}) | Type: {kind}]\n"
            f"{ch['text']}"
        )

    return all_chunks


def build_embeddings(chunks: list[dict[str, Any]]) -> np.ndarray:
    """Embed all chunks with Gemini API and return an L2-normalized float32 matrix."""
    if not config.GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add your Gemini API key."
        )

    from google import genai

    client = genai.Client(api_key=config.GEMINI_API_KEY)
    texts = [c["embed_text"] for c in chunks]
    vectors: list[list[float]] = []

    batch_size = config.EMBED_BATCH_SIZE
    total = len(texts)
    print(f"Generating Gemini embeddings ({config.GEMINI_EMBED_MODEL}) for {total} chunks...")

    for start in range(0, total, batch_size):
        batch = texts[start : start + batch_size]
        end = min(start + batch_size, total)

        for attempt in range(1, 4):
            try:
                resp = client.models.embed_content(
                    model=config.GEMINI_EMBED_MODEL,
                    contents=batch,
                )
                for emb in resp.embeddings:
                    vectors.append(emb.values)
                print(f"  Embedded {end}/{total}")
                break
            except Exception as exc:
                if attempt == 3:
                    raise
                err_str = str(exc)
                wait_s = 60 if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str else 2 ** attempt
                print(f"  Retry {attempt}/3 after error (waiting {wait_s}s): {err_str[:160]}")
                time.sleep(wait_s)

    mat = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def save_index(chunks: list[dict[str, Any]], embeddings: np.ndarray | None) -> None:
    """Persist chunks, BM25 tokens, and optional dense embeddings to data/."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    config.CHUNKS_PATH.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    bm25_tokens = [tokenize_for_bm25(c["embed_text"]) for c in chunks]
    config.BM25_TOKENS_PATH.write_text(
        json.dumps(bm25_tokens, ensure_ascii=False),
        encoding="utf-8",
    )

    if embeddings is not None:
        np.save(str(config.EMBEDDINGS_PATH), embeddings)

    text_count = sum(1 for c in chunks if c["type"] == "text")
    table_count = sum(1 for c in chunks if c["type"] == "table")
    print(f"\nSaved {len(chunks)} chunks ({text_count} text, {table_count} table) to {config.DATA_DIR}")
    print(f"  - Chunks:      {config.CHUNKS_PATH.name}")
    print(f"  - BM25 tokens: {config.BM25_TOKENS_PATH.name}")
    if embeddings is not None:
        print(f"  - Embeddings:  {config.EMBEDDINGS_PATH.name} {embeddings.shape}")
    else:
        print("  - Embeddings:  SKIPPED (--skip-embed)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest KLH_Document.pdf into RAG index")
    parser.add_argument("--pdf", type=Path, default=config.PDF_PATH, help="Path to KLH_Document.pdf")
    parser.add_argument("--skip-embed", action="store_true", help="Only extract chunks and BM25 tokens")
    args = parser.parse_args()

    chunks = extract_chunks(args.pdf, transcribe_images=not args.skip_embed)
    if not chunks:
        print("ERROR: No chunks were extracted from the PDF.", file=sys.stderr)
        return 1

    embeddings = None if args.skip_embed else build_embeddings(chunks)
    save_index(chunks, embeddings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
