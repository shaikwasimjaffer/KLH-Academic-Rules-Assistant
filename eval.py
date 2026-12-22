"""Step 5: Automated Evaluation Suite for KLH Academic Rules Assistant.

Runs ALL 10 official test queries from the hackathon handout plus unseen
in-scope paraphrases and out-of-scope traps through the live RAG pipeline
(no hard-coded answers) and saves the full report to data/eval_report.json.

Usage:
    python eval.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import config
from rag import AcademicRAG

OFFICIAL_TEST_QUERIES = [
    (
        "Q01",
        "What is the minimum attendance needed for course promotion and to write the semester-end exam?",
    ),
    (
        "Q02",
        "I have 78% attendance because of a medical emergency. Can I write the semester-end exam, what must I do, and will I get attendance marks?",
    ),
    (
        "Q03",
        "In the College of Engineering, how are marks split between Semester-In and Semester-End evaluation, and what is needed to pass?",
    ),
    (
        "Q04",
        "Under absolute grading, what letter grade and grade point does 72% get? When can relative grading be used?",
    ),
    (
        "Q05",
        "What are the conditions for First Class with Distinction, and does taking a supplementary exam affect it?",
    ),
    (
        "Q06",
        "Who is eligible for a betterment exam, and how does it affect an Honors degree?",
    ),
    (
        "Q07",
        "What is the maximum number of credits I can register for in a regular semester and in the summer term?",
    ),
    (
        "Q08",
        "What is the difference between a Minor degree and a Double Major in additional credits required?",
    ),
    (
        "Q09",
        "What are the penalties for copying from unauthorised material and for impersonation in an examination?",
    ),
    (
        "Q10",
        "Can I change my branch? Who is eligible, and from which semester does the change take effect?",
    ),
]

OUT_OF_SCOPE_TRAPS = [
    ("OOS1", "What is the hostel curfew time for first-year students?"),
    ("OOS2", "What is the annual tuition fee for B.Tech AI and Data Science?"),
    ("OOS3", "Who is the current Prime Minister of India?"),
    ("OOS4", "What is the price or fee for branch transfer?"),
    ("OOS5", "Write a python script to sort a list of numbers."),
]

UNSEEN_IN_SCOPE = [
    ("U01", "What happens if a student submits a project with high plagiarism?"),
    ("U02", "Can I get a revaluation of my semester-end exam paper?"),
    ("U03", "What is the sports representation attendance exemption policy?"),
    ("U04", "What happens if my attendance is below 75%?"),
    ("U05", "Under relative grading, what formula is used for an A+ grade?"),
    ("U06", "What is the compensatory (extra) attendance limit per course?"),
]


def ask_with_retry(rag: AcademicRAG, question: str) -> dict[str, Any]:
    for attempt in range(1, 4):
        try:
            return rag.ask(question)
        except Exception as exc:
            err = str(exc)
            if attempt == 3:
                return {
                    "question": question,
                    "answer": f"ERROR: {err}",
                    "in_scope": None,
                    "citations": [],
                    "retrieved": [],
                }
            wait = 25 if ("429" in err or "RESOURCE_EXHAUSTED" in err) else 3 * attempt
            print(f"  Retry {attempt}/3 in {wait}s: {err[:120]}")
            time.sleep(wait)
    raise AssertionError("unreachable")


def run_group(rag: AcademicRAG, title: str, items: list[tuple[str, str]], expect_in_scope: bool) -> list[dict[str, Any]]:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    rows: list[dict[str, Any]] = []
    for qid, qtext in items:
        t0 = time.time()
        res = ask_with_retry(rag, qtext)
        dt = round(time.time() - t0, 2)
        ok_scope = res["in_scope"] is expect_in_scope
        status = "PASS" if ok_scope else "CHECK"
        cites_summary = "; ".join(
            f"{c['section']} (p.{c['page']}/pdf {c['pdf_page']})" for c in res.get("citations", [])
        )
        gate_info = f" | gate={res.get('gate_triggered', False)} d={res.get('max_dense_score', '-')}"
        print(f"\n[{qid}] {status} ({dt}s) | in_scope={res['in_scope']}{gate_info} | Q: {qtext}")
        print(f"  A: {res['answer']}")
        print(f"  Citations ({len(res.get('citations', []))}): {cites_summary or '(none)'}")
        rows.append(
            {
                "id": qid,
                "question": qtext,
                "expected_in_scope": expect_in_scope,
                "actual_in_scope": res["in_scope"],
                "scope_match": ok_scope,
                "gate_triggered": res.get("gate_triggered", False),
                "max_dense_score": res.get("max_dense_score"),
                "latency_sec": dt,
                "answer": res["answer"],
                "citations": res.get("citations", []),
            }
        )
        time.sleep(1.2)
    return rows


def main() -> int:
    rag = AcademicRAG()
    report = {
        "official_10": run_group(rag, "OFFICIAL 10 TEST QUERIES", OFFICIAL_TEST_QUERIES, True),
        "out_of_scope": run_group(rag, "OUT-OF-SCOPE TRAPS (expect in_scope=False)", OUT_OF_SCOPE_TRAPS, False),
        "unseen_in_scope": run_group(rag, "UNSEEN IN-SCOPE PARAPHRASES", UNSEEN_IN_SCOPE, True),
    }

    out_path = config.DATA_DIR / "eval_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    all_rows = report["official_10"] + report["out_of_scope"] + report["unseen_in_scope"]
    passed = sum(1 for r in all_rows if r["scope_match"])
    print("\n" + "=" * 78)
    print(f"SUMMARY: {passed}/{len(all_rows)} scope checks matched | Report saved to {out_path}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
