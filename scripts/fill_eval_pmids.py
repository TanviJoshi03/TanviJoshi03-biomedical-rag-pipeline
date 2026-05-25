"""
Helper script: after ingestion, auto-populate relevant_pmids in query_set.json
by doing a quick BM25 search over the fetched abstracts.

This is a bootstrapping convenience — you should manually verify/correct the PMIDs.
Run: python scripts/fill_eval_pmids.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rank_bm25 import BM25Okapi
import config

abstracts_path = config.DATA_DIR / "abstracts.json"
if not abstracts_path.exists():
    print("Run `python main.py ingest` first.")
    sys.exit(1)

with open(abstracts_path) as f:
    docs = json.load(f)

corpus = [d["text"].lower().split() for d in docs]
bm25 = BM25Okapi(corpus)

with open(config.EVAL_QUERY_FILE) as f:
    queries = json.load(f)

for item in queries:
    scores = bm25.get_scores(item["question"].lower().split())
    top_idx = sorted(range(len(scores)), key=lambda i: -scores[i])[:5]
    item["relevant_pmids"] = [docs[i]["pmid"] for i in top_idx]
    print(f"Q: {item['question'][:60]}...")
    print(f"   PMIDs: {item['relevant_pmids']}\n")

with open(config.EVAL_QUERY_FILE, "w") as f:
    json.dump(queries, f, indent=2)

print(f"Updated {config.EVAL_QUERY_FILE}")
print("IMPORTANT: Manually review and correct the PMIDs before trusting evaluation scores.")
