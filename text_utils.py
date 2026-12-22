"""Lightweight text helpers shared between offline ingestion and runtime retrieval."""

from __future__ import annotations

import re


def tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer preserving numbers and percentages."""
    return re.findall(r"[a-z0-9]+%?", text.lower())
