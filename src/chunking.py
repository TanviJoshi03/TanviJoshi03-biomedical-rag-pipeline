"""
Two chunking strategies for comparison:
  1. fixed_size  — split by character count with overlap
  2. sentence    — group N sentences per chunk
"""
import re
from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    pmid: str
    title: str
    chunk_id: str
    strategy: str


# ── Strategy 1: Fixed-size character windows ──────────────────────────────────

def fixed_size_chunks(doc: dict, size: int, overlap: int) -> list[Chunk]:
    text = doc["text"]
    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(Chunk(
                text=chunk_text,
                pmid=doc["pmid"],
                title=doc["title"],
                chunk_id=f"{doc['pmid']}_fixed_{idx}",
                strategy="fixed",
            ))
        idx += 1
        start += size - overlap
    return chunks


# ── Strategy 2: Sentence-boundary windows ────────────────────────────────────

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def sentence_chunks(doc: dict, max_sentences: int) -> list[Chunk]:
    sentences = _SENTENCE_RE.split(doc["text"])
    sentences = [s.strip() for s in sentences if s.strip()]
    chunks = []
    for idx, start in enumerate(range(0, len(sentences), max_sentences)):
        group = sentences[start : start + max_sentences]
        chunk_text = " ".join(group)
        chunks.append(Chunk(
            text=chunk_text,
            pmid=doc["pmid"],
            title=doc["title"],
            chunk_id=f"{doc['pmid']}_sentence_{idx}",
            strategy="sentence",
        ))
    return chunks


# ── Public API ────────────────────────────────────────────────────────────────

def chunk_documents(
    docs: list[dict],
    strategy: str,
    chunk_size: int = 300,
    overlap: int = 50,
    max_sentences: int = 4,
) -> list[Chunk]:
    """
    strategy: "fixed" | "sentence"
    Returns flat list of Chunk objects across all documents.
    """
    if strategy not in ("fixed", "sentence"):
        raise ValueError(f"Unknown strategy '{strategy}'. Use 'fixed' or 'sentence'.")

    all_chunks: list[Chunk] = []
    for doc in docs:
        if strategy == "fixed":
            all_chunks.extend(fixed_size_chunks(doc, chunk_size, overlap))
        else:
            all_chunks.extend(sentence_chunks(doc, max_sentences))
    return all_chunks
