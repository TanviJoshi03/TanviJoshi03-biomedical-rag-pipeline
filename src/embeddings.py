"""
Thin wrapper around sentence-transformers.
Encodes text into L2-normalised vectors for cosine similarity via dot product.
"""
import numpy as np
from sentence_transformers import SentenceTransformer
import config


_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print(f"Loading embedding model '{config.EMBEDDING_MODEL}' ...")
        _model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _model


def embed(texts: list[str], batch_size: int = 64, show_progress: bool = True) -> np.ndarray:
    """Return shape (N, D) float32 array of L2-normalised embeddings."""
    model = _get_model()
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=True,   # cosine sim == dot product
        convert_to_numpy=True,
    )
    return vecs.astype(np.float32)


def embed_query(query: str) -> np.ndarray:
    """Return shape (1, D) float32 array for a single query."""
    return embed([query], show_progress=False)
