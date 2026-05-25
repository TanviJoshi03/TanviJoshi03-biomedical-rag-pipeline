"""
FAISS-backed vector store with save/load support.
Uses inner-product index on L2-normalised vectors → cosine similarity.
"""
import json
import pickle
from pathlib import Path

import faiss
import numpy as np

from src.chunking import Chunk
import config


class FAISSStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)   # inner product on normalised vecs
        self.chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        assert embeddings.shape[0] == len(chunks), "chunk/embedding count mismatch"
        self.index.add(embeddings)
        self.chunks.extend(chunks)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        """Return top-k (chunk, score) pairs, score in [0,1]."""
        scores, indices = self.index.search(query_vec, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(score)))
        return results

    # ── Persistence ──────────────────────────────────────────────────────────

    def save(self, directory: Path | None = None) -> None:
        directory = directory or config.INDEX_DIR
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "faiss.index"))
        with open(directory / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)
        with open(directory / "meta.json", "w") as f:
            json.dump({"dim": self.dim, "n_chunks": len(self.chunks)}, f)
        print(f"Saved FAISS index ({len(self.chunks)} chunks) → {directory}")

    @classmethod
    def load(cls, directory: Path | None = None) -> "FAISSStore":
        directory = directory or config.INDEX_DIR
        directory = Path(directory)
        with open(directory / "meta.json") as f:
            meta = json.load(f)
        store = cls(dim=meta["dim"])
        store.index = faiss.read_index(str(directory / "faiss.index"))
        with open(directory / "chunks.pkl", "rb") as f:
            store.chunks = pickle.load(f)
        print(f"Loaded FAISS index ({len(store.chunks)} chunks) from {directory}")
        return store
