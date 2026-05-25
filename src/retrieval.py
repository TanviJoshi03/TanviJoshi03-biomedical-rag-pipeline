"""
Two retrieval strategies:
  1. dense   — FAISS cosine similarity only
  2. hybrid  — Reciprocal Rank Fusion of dense + BM25
"""
from rank_bm25 import BM25Okapi

from src.chunking import Chunk
from src.vector_store import FAISSStore
import src.embeddings as embeddings
import config


class DenseRetriever:
    def __init__(self, store: FAISSStore):
        self.store = store

    def retrieve(self, query: str, k: int = config.TOP_K) -> list[tuple[Chunk, float]]:
        qvec = embeddings.embed_query(query)
        return self.store.search(qvec, k)


class HybridRetriever:
    """
    Reciprocal Rank Fusion (RRF) over dense + BM25 rankings.
    RRF score = sum(1 / (rank + 60)) — robust to score-scale differences.
    """
    RRF_K = 60

    def __init__(self, store: FAISSStore):
        self.store = store
        tokenised = [c.text.lower().split() for c in store.chunks]
        self.bm25 = BM25Okapi(tokenised)

    def retrieve(self, query: str, k: int = config.TOP_K) -> list[tuple[Chunk, float]]:
        chunks = self.store.chunks

        # ── Dense ranking ────────────────────────────────────────────────────
        qvec = embeddings.embed_query(query)
        dense_results = self.store.search(qvec, k=min(len(chunks), k * 4))
        dense_rank: dict[str, int] = {
            r.chunk_id: rank for rank, (r, _) in enumerate(dense_results, 1)
        }

        # ── BM25 ranking ─────────────────────────────────────────────────────
        bm25_scores = self.bm25.get_scores(query.lower().split())
        bm25_order = sorted(range(len(chunks)), key=lambda i: -bm25_scores[i])
        bm25_rank: dict[str, int] = {
            chunks[i].chunk_id: rank for rank, i in enumerate(bm25_order[:k * 4], 1)
        }

        # ── RRF fusion ───────────────────────────────────────────────────────
        all_ids = set(dense_rank) | set(bm25_rank)
        rrf_scores: dict[str, float] = {}
        for cid in all_ids:
            score = 0.0
            if cid in dense_rank:
                score += 1.0 / (dense_rank[cid] + self.RRF_K)
            if cid in bm25_rank:
                score += 1.0 / (bm25_rank[cid] + self.RRF_K)
            rrf_scores[cid] = score

        chunk_map = {c.chunk_id: c for c in chunks}
        ranked = sorted(rrf_scores.items(), key=lambda x: -x[1])[:k]
        return [(chunk_map[cid], score) for cid, score in ranked]
