# Biomedical RAG Pipeline — Setup & Usage

## Stack
| Component | Tool |
|-----------|------|
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Vector store | FAISS (in-memory, persisted to disk) |
| BM25 | `rank-bm25` |
| LLM | Ollama (local, `llama3`) |
| Data source | PubMed E-utilities API (free) |

---

## 1. Install Ollama

```bash
# macOS
brew install ollama
ollama pull llama3        # ~4 GB download
ollama serve              # starts the local API on port 11434
```

---

## 2. Set up Python environment

Python 3.14 is very new — if package installation fails, use 3.11 or 3.12:

```bash
# Option A: use your system Python (try this first)
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Option B: if faiss-cpu fails on Python 3.14
brew install python@3.12
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## 3. Run the pipeline (in order)

```bash
# Step 1: Fetch 500 PubMed abstracts on NSCLC
python main.py ingest

# Step 2: Build FAISS indexes for both chunking strategies (~2-5 min)
python main.py build --strategy both

# Step 3 (optional): Auto-populate eval query set with candidate PMIDs
python scripts/fill_eval_pmids.py
# Then manually open eval/query_set.json and verify/correct the relevant_pmids

# Step 4: Run a query
python main.py query "What are the first-line treatments for NSCLC?" --retrieval hybrid

# Step 5: Evaluate a single configuration
python main.py eval --chunking fixed --retrieval hybrid

# Step 6: Run the full 2x2 comparison matrix
python scripts/compare_strategies.py
```

---

## 4. Configuration

Edit `config.py` to change:
- `PUBMED_SEARCH_TERM` — disease area / query
- `PUBMED_MAX_RESULTS` — number of abstracts (500 default)
- `OLLAMA_MODEL` — swap to `mistral`, `llama3:8b`, etc.
- `TOP_K` — number of chunks retrieved per query
- `EMBEDDING_MODEL` — swap to a larger sentence-transformers model

---

## Project structure

```
.
├── config.py                   # All tunable parameters
├── main.py                     # CLI entry point
├── requirements.txt
├── src/
│   ├── ingest.py               # PubMed API fetcher
│   ├── chunking.py             # Fixed-size + sentence-boundary chunking
│   ├── embeddings.py           # sentence-transformers wrapper
│   ├── vector_store.py         # FAISS store (save/load)
│   ├── retrieval.py            # Dense + hybrid RRF retrieval
│   ├── generation.py           # Ollama generation
│   ├── pipeline.py             # End-to-end RAG pipeline
│   └── evaluation.py           # Precision@k, MRR, Faithfulness
├── scripts/
│   ├── build_index.py          # Build FAISS index for a strategy
│   ├── fill_eval_pmids.py      # Bootstrap eval query set PMIDs
│   └── compare_strategies.py   # 2x2 strategy comparison table
├── eval/
│   └── query_set.json          # 20 labeled evaluation questions
└── data/
    ├── abstracts.json           # Fetched PubMed abstracts
    └── index/                   # FAISS index files
        ├── fixed/
        └── sentence/
```
