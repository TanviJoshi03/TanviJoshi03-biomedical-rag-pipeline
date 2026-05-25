"""
Evaluation framework for the RAG pipeline.

Metrics:
  - Precision@k    : fraction of top-k retrieved chunks whose PMID is in the relevant set
  - MRR            : Mean Reciprocal Rank (rank of first relevant chunk)
  - Faithfulness   : token-overlap between answer and retrieved context (F1-style)

Requires eval/query_set.json — a list of:
  {
    "question": "...",
    "relevant_pmids": ["12345678", ...],   // ground-truth relevant PubMed IDs
    "reference_answer": "..."              // optional, used for future ROUGE extension
  }
"""
import json
import re
from collections import Counter
from pathlib import Path

from src.chunking import Chunk
import config


def load_query_set(path: Path | None = None) -> list[dict]:
    path = path or config.EVAL_QUERY_FILE
    with open(path) as f:
        return json.load(f)


# ── Retrieval metrics ─────────────────────────────────────────────────────────

def precision_at_k(retrieved: list[tuple[Chunk, float]], relevant_pmids: set[str], k: int) -> float:
    top_k = retrieved[:k]
    hits = sum(1 for chunk, _ in top_k if chunk.pmid in relevant_pmids)
    return hits / k if k > 0 else 0.0


def reciprocal_rank(retrieved: list[tuple[Chunk, float]], relevant_pmids: set[str]) -> float:
    for rank, (chunk, _) in enumerate(retrieved, 1):
        if chunk.pmid in relevant_pmids:
            return 1.0 / rank
    return 0.0


# ── Faithfulness (token overlap) ──────────────────────────────────────────────

def _tokenise(text: str) -> Counter:
    tokens = re.findall(r"\b[a-z]{3,}\b", text.lower())
    return Counter(tokens)


def faithfulness_score(answer: str, retrieved: list[tuple[Chunk, float]]) -> float:
    """
    Token-level F1 between answer tokens and context tokens.
    Score 1.0 = every answer token appears in context; 0.0 = no overlap.
    This is a proxy — use an LLM-based NLI check for production.
    """
    context = " ".join(chunk.text for chunk, _ in retrieved)
    answer_tokens = _tokenise(answer)
    context_tokens = _tokenise(context)

    if not answer_tokens:
        return 0.0

    overlap = sum((answer_tokens & context_tokens).values())
    precision = overlap / sum(answer_tokens.values())
    recall = overlap / sum(context_tokens.values()) if context_tokens else 0.0

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# ── Full evaluation run ───────────────────────────────────────────────────────

def evaluate(pipeline, k: int = config.TOP_K, retrieval_only: bool = False) -> dict:
    """
    Run all queries through `pipeline` and compute mean metrics.

    retrieval_only=True  — skip LLM generation; faithfulness is computed using
                           the top-1 retrieved chunk text as a proxy answer.
                           Use this when no LLM backend is available.
    """
    queries = load_query_set()
    results = []

    for item in queries:
        question = item["question"]
        relevant = set(item.get("relevant_pmids", []))

        if retrieval_only:
            retrieved = pipeline.retriever.retrieve(question, k=k)
            proxy_answer = retrieved[0][0].text if retrieved else ""
        else:
            rag_result = pipeline.query(question, k=k)
            retrieved = rag_result.retrieved
            proxy_answer = rag_result.answer

        p_at_k = precision_at_k(retrieved, relevant, k)
        rr = reciprocal_rank(retrieved, relevant)
        faith = faithfulness_score(proxy_answer, retrieved)

        results.append({
            "question": question,
            "precision_at_k": p_at_k,
            "reciprocal_rank": rr,
            "faithfulness": faith,
            "answer": proxy_answer,
        })

    n = len(results)
    summary = {
        "n_queries": n,
        "retrieval_strategy": pipeline.retrieval_strategy,
        "chunking_strategy": pipeline.chunking_strategy,
        "mean_precision_at_k": sum(r["precision_at_k"] for r in results) / n,
        "MRR": sum(r["reciprocal_rank"] for r in results) / n,
        "mean_faithfulness": sum(r["faithfulness"] for r in results) / n,
        "retrieval_only": retrieval_only,
    }
    return {"summary": summary, "per_query": results}


def print_summary(eval_output: dict) -> None:
    s = eval_output["summary"]
    print(f"\n{'='*55}")
    print(f"  Evaluation Summary")
    print(f"  Chunking:  {s['chunking_strategy']}")
    print(f"  Retrieval: {s['retrieval_strategy']}")
    print(f"{'='*55}")
    print(f"  Queries evaluated : {s['n_queries']}")
    print(f"  Precision@{config.TOP_K}       : {s['mean_precision_at_k']:.3f}")
    print(f"  MRR               : {s['MRR']:.3f}")
    print(f"  Faithfulness      : {s['mean_faithfulness']:.3f}")
    print(f"{'='*55}\n")
