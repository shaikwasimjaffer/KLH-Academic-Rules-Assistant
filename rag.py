"""Step 2b: Grounded Gemini RAG Engine with Strict Citations & Abstention.

Usage (CLI test):
    python rag.py "What is the minimum attendance needed for course promotion?"
"""

from __future__ import annotations

from collections import OrderedDict
import json
import re
import sys
import time
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

import config
from retriever import HybridRetriever

NOT_AVAILABLE_MSG = (
    "This information is not available in the provided KLH regulations document."
)

SYSTEM_INSTRUCTION = f"""You are the KLH Academic Rules Assistant for the Y25 B.Tech. Artificial Intelligence and Data Science regulations.

STRICT GROUNDING RULES:
1. Answer ONLY using the facts explicitly stated in the provided PASSAGES below.
2. Do NOT use outside knowledge, assumptions, or general university norms.
3. If the provided passages do NOT contain enough information to answer the question (or only cover part of a completely unrelated question), set `in_scope` to false, set `answer` to "{NOT_AVAILABLE_MSG}", and leave `citations` empty.
4. For multi-part questions, address EVERY part that is supported by the passages. If one specific sub-part is not covered in the passages, explicitly state that part is not specified in the document.
5. For every factual claim, cite the exact `section`, `page` (printed page number), and `pdf_page` copied verbatim from the matching passage header—never invent section names or page numbers.
6. Quote exact numbers, percentages, grade points, credit limits, and penalty clauses accurately. Copy mathematical and Greek symbols (such as μ, σ, >=, <=) verbatim as clean Unicode characters.
7. Format answers cleanly for readability: start with a brief direct sentence when helpful, put every distinct rule/item/clause on its own newline using Markdown bullets (`- **Label:** detail`) or numbered lines (`1. ...`), and NEVER pack multiple numbered items (`1. ... 2. ... 3. ...`) into a single paragraph.
8. In each citation's `excerpt`, include a brief verbatim quote (1–2 sentences or the relevant table row) from that passage supporting your answer.
"""


class Citation(BaseModel):
    section: str = Field(description="Exact section name from the passage header.")
    page: int = Field(description="Printed document page number from the passage header.")
    pdf_page: int = Field(description="1-indexed PDF page number from the passage header.")
    excerpt: str = Field(description="Short verbatim excerpt or table row supporting the answer.")


class RAGResponse(BaseModel):
    answer: str = Field(description="Grounded answer or exact abstention message.")
    in_scope: bool = Field(description="True if answered from the document, False if not available.")
    citations: list[Citation] = Field(default_factory=list, description="Sources used from retrieved passages.")


def _verify_and_dedupe_citations(
    citations: list[Citation],
    passages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Verify every citation against retrieved chunk metadata and deduplicate.

    Prevents any hallucinated section name or off-by-one page number from
    ever reaching the UI or evaluation report.
    """
    by_sec_page: dict[tuple[str, int], dict[str, Any]] = {
        (p["section"].strip().lower(), int(p["page"])): p for p in passages
    }
    verified: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str]] = set()

    for c in citations:
        key = (c.section.strip().lower(), int(c.page))
        matched = by_sec_page.get(key)

        if matched is None and c.excerpt.strip():
            # Fallback: locate the retrieved chunk containing the excerpt prefix
            probe = re.sub(r"\s+", " ", c.excerpt.lower()).strip()[:80]
            for p in passages:
                norm_text = re.sub(r"\s+", " ", p["text"].lower())
                if probe and probe[:45] in norm_text:
                    matched = p
                    break

        if matched is None:
            continue  # drop unverifiable citations

        norm_excerpt = re.sub(r"\s+", " ", c.excerpt.strip())
        dedupe_key = (matched["section"].lower(), int(matched["page"]), norm_excerpt.lower()[:80])
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)

        verified.append(
            {
                "section": matched["section"],
                "page": int(matched["page"]),
                "pdf_page": int(matched["pdf_page"]),
                "excerpt": norm_excerpt,
            }
        )
    return verified


def _format_context(passages: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for i, ch in enumerate(passages, start=1):
        kind = "TABLE" if ch.get("type") == "table" else "TEXT"
        blocks.append(
            f"--- PASSAGE {i} ---\n"
            f"Section: {ch['section']}\n"
            f"Page: {ch['page']}\n"
            f"PDF Page: {ch['pdf_page']}\n"
            f"Type: {kind}\n"
            f"Content:\n{ch['text']}"
        )
    return "\n\n".join(blocks)


class AcademicRAG:
    """End-to-end Hybrid Retrieval + Grounded Gemini Generation pipeline."""

    def __init__(self, retriever: HybridRetriever | None = None) -> None:
        self.retriever = retriever or HybridRetriever()
        self.client = genai.Client(api_key=config.GEMINI_API_KEY)
        self._answer_cache: OrderedDict[tuple[str, int], dict[str, Any]] = OrderedDict()
        self._cache_max = 128

    def ask(self, question: str, top_k: int = config.TOP_K) -> dict[str, Any]:
        t_start = time.perf_counter()
        question = question.strip()
        if not question:
            return {
                "question": question,
                "answer": "Please enter a question about the KLH academic regulations.",
                "in_scope": False,
                "citations": [],
                "retrieved": [],
                "timing_ms": {"total": 0, "cached": False},
            }

        cache_key = (re.sub(r"\s+", " ", question.lower()), top_k)
        if cache_key in self._answer_cache:
            self._answer_cache.move_to_end(cache_key)
            cached = dict(self._answer_cache[cache_key])
            cached["question"] = question
            cached["timing_ms"] = {
                "retrieval": 0,
                "llm": 0,
                "total": round((time.perf_counter() - t_start) * 1000, 1),
                "cached": True,
            }
            return cached

        t_ret0 = time.perf_counter()
        passages = self.retriever.retrieve(question, top_k=top_k)
        retrieval_ms = round((time.perf_counter() - t_ret0) * 1000, 1)
        max_dense = max((p["dense_score"] for p in passages), default=0.0)
        if not passages or max_dense < config.MIN_DENSE_SCORE:
            res = {
                "question": question,
                "answer": NOT_AVAILABLE_MSG,
                "in_scope": False,
                "citations": [],
                "max_dense_score": round(float(max_dense), 4),
                "gate_triggered": bool(passages),
                "retrieved": [],
                "timing_ms": {
                    "retrieval": retrieval_ms,
                    "llm": 0,
                    "total": round((time.perf_counter() - t_start) * 1000, 1),
                    "cached": False,
                },
            }
            self._answer_cache[cache_key] = res
            if len(self._answer_cache) > self._cache_max:
                self._answer_cache.popitem(last=False)
            return res

        context = _format_context(passages)
        user_prompt = (
            f"PASSAGES:\n{context}\n\n"
            f"USER QUESTION:\n{question}\n\n"
            "Answer strictly from the PASSAGES above and return the structured JSON response."
        )

        t_llm0 = time.perf_counter()
        parsed: RAGResponse | None = None
        last_err: Exception | None = None
        for attempt in range(1, 4):
            try:
                token_budget = 4096 if attempt == 1 else 6144
                extra_note = (
                    ""
                    if attempt == 1
                    else "\n\nIMPORTANT: Keep each citation excerpt concise (max 1 sentence) and return valid complete JSON."
                )
                resp = self.client.models.generate_content(
                    model=config.GEMINI_CHAT_MODEL,
                    contents=user_prompt + extra_note,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.0,
                        max_output_tokens=token_budget,
                        response_mime_type="application/json",
                        response_schema=RAGResponse,
                    ),
                )
                raw_text = (resp.text or "").strip()
                parsed = RAGResponse.model_validate_json(raw_text)
                break
            except ValidationError as exc:
                last_err = exc
                if attempt == 3:
                    # Graceful fallback: extract plain text answer so UI never crashes on JSON parse
                    m = re.search(r'"answer"\s*:\s*"((?:\\.|[^"\\])*)', raw_text)
                    fallback_ans = (
                        m.group(1).encode("utf-8").decode("unicode_escape", errors="ignore")
                        if m
                        else raw_text
                    ).strip()
                    if fallback_ans:
                        parsed = RAGResponse(
                            answer=fallback_ans,
                            in_scope=NOT_AVAILABLE_MSG.lower() not in fallback_ans.lower(),
                            citations=[],
                        )
                        break
                    raise
                time.sleep(0.6)
            except Exception as exc:
                last_err = exc
                err_str = str(exc)
                if attempt == 3 or not any(k in err_str for k in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")):
                    raise
                time.sleep(1.5 * attempt if "503" in err_str or "UNAVAILABLE" in err_str else 8)
        if parsed is None:
            raise last_err or RuntimeError("Empty response from Gemini.")
        llm_ms = round((time.perf_counter() - t_llm0) * 1000, 1)

        # Verify & deduplicate citations against retrieved metadata; drop any on abstention
        citations = [] if not parsed.in_scope else _verify_and_dedupe_citations(parsed.citations, passages)
        answer = parsed.answer if parsed.in_scope else NOT_AVAILABLE_MSG

        result = {
            "question": question,
            "answer": answer,
            "in_scope": parsed.in_scope,
            "citations": citations,
            "max_dense_score": round(float(max_dense), 4),
            "gate_triggered": False,
            "retrieved": [
                {
                    "id": p["id"],
                    "section": p["section"],
                    "page": p["page"],
                    "pdf_page": p["pdf_page"],
                    "type": p["type"],
                    "dense_score": p["dense_score"],
                    "bm25_score": p["bm25_score"],
                    "rrf_score": p["rrf_score"],
                    "text": p["text"],
                }
                for p in passages
            ],
            "timing_ms": {
                "retrieval": retrieval_ms,
                "llm": llm_ms,
                "total": round((time.perf_counter() - t_start) * 1000, 1),
                "cached": False,
            },
        }
        self._answer_cache[cache_key] = result
        if len(self._answer_cache) > self._cache_max:
            self._answer_cache.popitem(last=False)
        return result


def main() -> int:
    if len(sys.argv) < 2:
        print('Usage: python rag.py "Your question here"')
        return 1
    question = " ".join(sys.argv[1:])
    rag = AcademicRAG()
    result = rag.ask(question)

    print("\n" + "=" * 70)
    print(f"Q: {result['question']}")
    print(f"In Scope: {result['in_scope']}")
    print("-" * 70)
    print(result["answer"])
    if result["citations"]:
        print("-" * 70)
        print("Citations:")
        for c in result["citations"]:
            print(f"  - [{c['section']}, Page {c['page']} (PDF p.{c['pdf_page']})]")
            print(f"    \"{c['excerpt']}\"")
    print("=" * 70 + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
