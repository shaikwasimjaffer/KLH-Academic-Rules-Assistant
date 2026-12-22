"""Step 2a: Hybrid Retriever (Gemini Dense Embeddings + BM25 + RRF).

Combines semantic vector similarity with exact keyword matching via Reciprocal
Rank Fusion (RRF) so both natural-language questions and exact academic terms
(e.g., '72%', '78%', 'impersonation', 'Minor', 'Double Major') retrieve cleanly.
"""

from __future__ import annotations

from collections import OrderedDict
import json
import re
from typing import Any

import numpy as np
from google import genai
from rank_bm25 import BM25Okapi

import config
from text_utils import tokenize_for_bm25


class HybridRetriever:
    """In-memory hybrid retriever backed by data/chunks.json, embeddings.npy, and BM25."""

    def __init__(self) -> None:
        if not config.CHUNKS_PATH.exists():
            raise FileNotFoundError(
                f"Index not found at {config.CHUNKS_PATH}. Run `python ingest.py` first."
            )
        if not config.EMBEDDINGS_PATH.exists():
            raise FileNotFoundError(
                f"Embeddings not found at {config.EMBEDDINGS_PATH}. Run `python ingest.py` first."
            )
        if not config.BM25_TOKENS_PATH.exists():
            raise FileNotFoundError(
                f"BM25 tokens not found at {config.BM25_TOKENS_PATH}. Run `python ingest.py` first."
            )

        self.chunks: list[dict[str, Any]] = json.loads(
            config.CHUNKS_PATH.read_text(encoding="utf-8")
        )
        self.embeddings: np.ndarray = np.load(str(config.EMBEDDINGS_PATH)).astype(np.float32)
        self.bm25_tokens: list[list[str]] = json.loads(
            config.BM25_TOKENS_PATH.read_text(encoding="utf-8")
        )
        self.bm25 = BM25Okapi(self.bm25_tokens)

        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set in .env.")
        self.client = genai.Client(api_key=config.GEMINI_API_KEY)
        self._embed_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_max = 128

    def _normalize_query(self, query: str) -> str:
        return re.sub(r"\s+", " ", query.strip().lower())

    def _embed_query(self, query: str) -> np.ndarray:
        key = self._normalize_query(query)
        if key in self._embed_cache:
            self._embed_cache.move_to_end(key)
            return self._embed_cache[key]

        resp = self.client.models.embed_content(
            model=config.GEMINI_EMBED_MODEL,
            contents=query,
        )
        vec = np.asarray(resp.embeddings[0].values, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm

        self._embed_cache[key] = vec
        if len(self._embed_cache) > self._cache_max:
            self._embed_cache.popitem(last=False)
        return vec

    def retrieve(
        self,
        query: str,
        top_k: int = config.TOP_K,
        rrf_k: int = config.RRF_K,
        candidate_pool: int = 20,
    ) -> list[dict[str, Any]]:
        """Return top_k chunks ranked by Reciprocal Rank Fusion of dense + BM25."""
        if not query.strip():
            return []

        n = len(self.chunks)
        pool = min(candidate_pool, n)

        # 1) Dense cosine similarity (embeddings are L2-normalized)
        q_vec = self._embed_query(query)
        dense_scores = self.embeddings @ q_vec
        dense_order = np.argsort(-dense_scores)[:pool]
        dense_ranks = {int(idx): rank for rank, idx in enumerate(dense_order, start=1)}

        # 2) BM25 keyword scores
        q_tokens = tokenize_for_bm25(query)
        bm25_scores = self.bm25.get_scores(q_tokens) if q_tokens else np.zeros(n, dtype=np.float32)
        bm25_order = np.argsort(-bm25_scores)[:pool]
        bm25_ranks = {
            int(idx): rank
            for rank, idx in enumerate(bm25_order, start=1)
            if bm25_scores[idx] > 0
        }

        # 3) Reciprocal Rank Fusion (RRF)
        candidates = set(dense_ranks) | set(bm25_ranks)
        scored: list[tuple[float, int]] = []
        for idx in candidates:
            rrf = 0.0
            if idx in dense_ranks:
                rrf += 1.0 / (rrf_k + dense_ranks[idx])
            if idx in bm25_ranks:
                rrf += 1.0 / (rrf_k + bm25_ranks[idx])
            scored.append((rrf, idx))

        scored.sort(key=lambda x: x[0], reverse=True)

        results: list[dict[str, Any]] = []
        for rrf_score, idx in scored[:top_k]:
            ch = dict(self.chunks[idx])
            ch["dense_score"] = round(float(dense_scores[idx]), 4)
            ch["bm25_score"] = round(float(bm25_scores[idx]), 4)
            ch["rrf_score"] = round(float(rrf_score), 5)
            results.append(ch)
        return results
