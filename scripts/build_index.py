"""
Build (or rebuild) the FAISS index for a given chunking strategy.

Usage:
  python scripts/build_index.py --strategy fixed
  python scripts/build_index.py --strategy sentence
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import config
from src.chunking import chunk_documents
from src.embeddings import embed
from src.vector_store import FAISSStore


def build(strategy: str, abstracts_path: Path | None = None) -> FAISSStore:
    abstracts_path = abstracts_path or config.DATA_DIR / "abstracts.json"

    if not abstracts_path.exists():
        print(f"[ERROR] Abstracts not found at {abstracts_path}")
        print("Run: python src/ingest.py")
        sys.exit(1)

    with open(abstracts_path) as f:
        docs = json.load(f)

    print(f"Chunking {len(docs)} documents (strategy='{strategy}') ...")
    chunks = chunk_documents(
        docs,
        strategy=strategy,
        chunk_size=config.FIXED_CHUNK_SIZE,
        overlap=config.FIXED_CHUNK_OVERLAP,
        max_sentences=config.SENTENCE_CHUNK_MAX_SENTENCES,
    )
    print(f"Created {len(chunks)} chunks")

    texts = [c.text for c in chunks]
    print("Embedding chunks ...")
    vecs = embed(texts)

    dim = vecs.shape[1]
    store = FAISSStore(dim=dim)
    store.add(chunks, vecs)

    save_dir = config.INDEX_DIR / strategy
    store.save(save_dir)
    return store


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--strategy",
        choices=["fixed", "sentence", "both"],
        default="both",
        help="Chunking strategy to build index for",
    )
    args = parser.parse_args()

    if args.strategy == "both":
        build("fixed")
        build("sentence")
    else:
        build(args.strategy)
