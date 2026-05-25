"""
RAG Pipeline CLI — entry point for querying and evaluation.

Commands:
  ingest                       Fetch PubMed abstracts
  build   [--strategy fixed|sentence|both]   Build FAISS index(es)
  query   <question>           Run a single query (interactive if omitted)
  eval    [--chunking C] [--retrieval R]     Run full evaluation

Examples:
  python main.py ingest
  python main.py build --strategy both
  python main.py query "What are the first-line treatments for NSCLC?"
  python main.py eval --chunking fixed --retrieval hybrid
"""
import argparse
import json
import sys
from pathlib import Path

import config
from src.vector_store import FAISSStore
from src.pipeline import RAGPipeline
import src.evaluation as evaluation


def cmd_ingest(_args):
    from src.ingest import run
    run()


def cmd_build(args):
    from scripts.build_index import build
    strategy = args.strategy
    if strategy == "both":
        build("fixed")
        build("sentence")
    else:
        build(strategy)


def cmd_query(args):
    chunking = args.chunking
    retrieval = args.retrieval

    index_dir = config.INDEX_DIR / chunking
    if not index_dir.exists():
        print(f"[ERROR] No index found for chunking='{chunking}'. Run: python main.py build --strategy {chunking}")
        sys.exit(1)

    store = FAISSStore.load(index_dir)
    pipeline = RAGPipeline(store, retrieval_strategy=retrieval, chunking_strategy=chunking)

    question = " ".join(args.question) if args.question else None
    if not question:
        question = input("Enter your question: ").strip()

    print(f"\nQuery: {question}")
    print(f"Retrieval: {retrieval} | Chunking: {chunking}\n")

    result = pipeline.query(question)

    print("── Retrieved chunks ──────────────────────────────────")
    for i, (chunk, score) in enumerate(result.retrieved, 1):
        print(f"[{i}] score={score:.3f} | PMID={chunk.pmid}")
        print(f"    {chunk.text[:200]}...")
        print()

    print("── Answer ────────────────────────────────────────────")
    print(result.answer)
    print()


def cmd_eval(args):
    chunking = args.chunking
    retrieval = args.retrieval

    index_dir = config.INDEX_DIR / chunking
    if not index_dir.exists():
        print(f"[ERROR] No index found for chunking='{chunking}'. Run: python main.py build --strategy {chunking}")
        sys.exit(1)

    if not config.EVAL_QUERY_FILE.exists():
        print(f"[ERROR] Query set not found at {config.EVAL_QUERY_FILE}")
        print("Create eval/query_set.json with your labeled questions.")
        sys.exit(1)

    store = FAISSStore.load(index_dir)
    pipeline = RAGPipeline(store, retrieval_strategy=retrieval, chunking_strategy=chunking)

    print(f"Evaluating: chunking={chunking}, retrieval={retrieval}")
    result = evaluation.evaluate(pipeline)
    evaluation.print_summary(result)

    out_path = config.DATA_DIR / f"eval_{chunking}_{retrieval}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Full results saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Biomedical RAG Pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="Fetch PubMed abstracts")

    p_build = sub.add_parser("build", help="Build FAISS index")
    p_build.add_argument("--strategy", choices=["fixed", "sentence", "both"], default="both")

    p_query = sub.add_parser("query", help="Run a query")
    p_query.add_argument("question", nargs="*", help="Question text")
    p_query.add_argument("--chunking", choices=["fixed", "sentence"], default="fixed")
    p_query.add_argument("--retrieval", choices=["dense", "hybrid"], default="hybrid")

    p_eval = sub.add_parser("eval", help="Run evaluation suite")
    p_eval.add_argument("--chunking", choices=["fixed", "sentence"], default="fixed")
    p_eval.add_argument("--retrieval", choices=["dense", "hybrid"], default="hybrid")

    args = parser.parse_args()
    dispatch = {
        "ingest": cmd_ingest,
        "build": cmd_build,
        "query": cmd_query,
        "eval": cmd_eval,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
