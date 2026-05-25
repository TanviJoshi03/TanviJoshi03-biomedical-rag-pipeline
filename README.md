# Domain-Specific RAG Pipeline with Evaluation

End-to-end Retrieval-Augmented Generation system over **492 biomedical PubMed abstracts** (non-small cell lung cancer / NSCLC). Compares two chunking strategies × two retrieval strategies across three evaluation metrics.

---

## Motivation

RAG is the dominant pattern in applied LLM engineering — but most demos skip evaluation entirely. This project treats evaluation as a first-class concern: every configuration is scored on Precision@5, MRR, and Faithfulness over a 20-query labeled benchmark.

Domain chosen: NSCLC oncology literature, reflecting real pharma/biomedical ML work.

---

## Architecture

```
PubMed API (NCBI E-utilities)
        │
        ▼
  492 Abstracts (data/abstracts.json)
        │
   ┌────┴─────┐
   │ Chunking │   Strategy A: Fixed-size (300 chars, 50 overlap) → 2376 chunks
   └────┬─────┘   Strategy B: Sentence-boundary (4 sentences)   →  964 chunks
        │
        ▼
  Embeddings (all-MiniLM-L6-v2, 384-dim, L2-normalised)
        │
        ▼
   FAISS IndexFlatIP  (cosine similarity via dot product)
        │
   ┌────┴──────────────────────┐
   │ Retrieval                 │
   │  • Dense: FAISS top-k     │
   │  • Hybrid: RRF(Dense+BM25)│
   └────┬──────────────────────┘
        │
        ▼
  Ollama LLM (llama3.2:1b, local)
        │
        ▼
  Grounded Answer + Evaluation Metrics
```

---

## Stack

| Layer | Tool |
|-------|------|
| Data source | NCBI PubMed E-utilities (free, no API key) |
| Embeddings | `sentence-transformers` — `all-MiniLM-L6-v2` |
| Vector store | FAISS (`IndexFlatIP`) |
| Sparse retrieval | `rank-bm25` (BM25Okapi) |
| Hybrid fusion | Reciprocal Rank Fusion (RRF, k=60) |
| LLM | Ollama — `llama3.2:1b` (local, no API cost) |
| Language | Python 3.14 |

---

## Evaluation Results

**20 NSCLC queries** evaluated across all 4 strategy combinations.

### Summary Table

```
========================================================================
Chunking     Retrieval     P@5     MRR   Faithful
========================================================================
fixed        dense       0.340   0.508      0.220
fixed        hybrid      0.530   0.743      0.222
sentence     dense       0.300   0.524      0.197
sentence     hybrid      0.560   0.833      0.149
========================================================================
```

### Metric Definitions

| Metric | Definition |
|--------|-----------|
| **Precision@5** | Fraction of top-5 retrieved chunks whose source PMID is in the ground-truth relevant set |
| **MRR** | Mean Reciprocal Rank — `1/rank` of the first relevant chunk, averaged over all queries |
| **Faithfulness** | Token-level F1 between the LLM answer and the retrieved context (measures hallucination risk) |

### Plots

**Strategy comparison — all metrics:**
![Strategy Comparison](data/strategy_comparison.png)

**Per-metric breakdown:**
![Per-Metric Breakdown](data/per_metric_breakdown.png)

---

## Key Findings

1. **Hybrid retrieval (RRF) dominates on all retrieval metrics.** Across both chunking strategies, adding BM25 to dense retrieval lifted MRR by +0.24–0.31 and P@5 by +0.19–0.26. The MRR gain (0.51 → 0.74 for fixed, 0.52 → 0.83 for sentence) shows the first relevant result is consistently ranked higher.

2. **Sentence-boundary chunking wins on retrieval, loses slightly on faithfulness.** `sentence + hybrid` achieved the best P@5 (0.560) and MRR (0.833), but the lowest faithfulness (0.149). Longer, semantically coherent chunks retrieve better but produce LLM answers that diverge more from context token distributions.

3. **Fixed-size chunking preserves faithfulness.** `fixed + hybrid` scored 0.222 on faithfulness vs 0.149 for `sentence + hybrid` — the granular chunks keep the LLM tightly anchored to the retrieved text.

4. **Dense-only retrieval is consistently weak on MRR.** Embedding similarity alone places the first relevant result at rank ~2 on average (MRR ≈ 0.51). Adding BM25 keyword matching via RRF pushes it to rank ~1.2 (MRR ≈ 0.83) — critical for biomedical queries with specific drug/gene names like "osimertinib" or "KRAS G12C".

5. **Best configuration for Q&A:** `sentence + hybrid` (highest recall); for faithful grounding: `fixed + hybrid` (best precision-faithfulness balance).

---

## Project Structure

```
.
├── config.py                     # All tunable parameters
├── main.py                       # CLI: ingest | build | query | eval
├── requirements.txt
├── src/
│   ├── ingest.py                 # PubMed E-utilities fetcher
│   ├── chunking.py               # Fixed-size + sentence-boundary chunking
│   ├── embeddings.py             # sentence-transformers wrapper
│   ├── vector_store.py           # FAISS store with save/load
│   ├── retrieval.py              # Dense + Hybrid RRF retrieval
│   ├── generation.py             # Ollama REST API generation
│   ├── pipeline.py               # Composed RAGPipeline
│   └── evaluation.py             # Precision@k, MRR, Faithfulness
├── scripts/
│   ├── build_index.py            # Build FAISS index per strategy
│   ├── fill_eval_pmids.py        # Bootstrap eval labels via BM25
│   └── compare_strategies.py     # 2×2 matrix eval + plots
├── eval/
│   └── query_set.json            # 20 labeled NSCLC queries
└── data/
    ├── abstracts.json            # 492 PubMed abstracts
    ├── strategy_comparison.png   # Result plots
    ├── per_metric_breakdown.png
    └── index/
        ├── fixed/                # FAISS + chunk pickles
        └── sentence/
```

---

## Quickstart

### 1. Install Ollama + pull a model

```bash
brew install ollama
brew services start ollama
ollama pull llama3.2:1b
```

### 2. Python environment

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 3. Run the pipeline

```bash
# Fetch 500 PubMed abstracts
python main.py ingest

# Build FAISS indexes (both chunking strategies, ~2 min)
python main.py build --strategy both

# Auto-label eval queries (then manually verify eval/query_set.json)
python scripts/fill_eval_pmids.py

# Run a single query
python main.py query "What are the first-line treatments for NSCLC?" --retrieval hybrid

# Full 2×2 evaluation + plots
python scripts/compare_strategies.py --with-generation
```

### 4. Single query example

```
$ python main.py query "What is the role of EGFR mutations in NSCLC?" --retrieval hybrid --chunking sentence

── Retrieved chunks ──────────────────────────────────
[1] score=0.812 | PMID=42174600
    EGFR mutations are present in approximately 10-15% of Caucasian and 30-40%
    of Asian NSCLC patients. These mutations sensitize tumors to EGFR tyrosine
    kinase inhibitors (TKIs) such as erlotinib, gefitinib, and osimertinib...

[2] score=0.798 | PMID=42170243
    Third-generation EGFR TKIs like osimertinib have demonstrated superior
    progression-free survival compared to first-generation agents in patients
    harboring EGFR exon 19 deletions or L858R substitutions...

── Answer ────────────────────────────────────────────
EGFR mutations, particularly exon 19 deletions and L858R substitutions, are
present in 10-40% of NSCLC patients (varying by ethnicity) and are the primary
predictive biomarker for EGFR TKI therapy. Third-generation TKIs like
osimertinib are now preferred first-line agents due to superior PFS and
improved CNS penetration compared to earlier-generation drugs.
```

---

## Configuration

All parameters are in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `PUBMED_SEARCH_TERM` | `"non-small cell lung cancer treatment"` | PubMed query |
| `PUBMED_MAX_RESULTS` | `500` | Number of abstracts to fetch |
| `EMBEDDING_MODEL` | `"all-MiniLM-L6-v2"` | sentence-transformers model |
| `FIXED_CHUNK_SIZE` | `300` | Characters per fixed chunk |
| `FIXED_CHUNK_OVERLAP` | `50` | Character overlap between fixed chunks |
| `SENTENCE_CHUNK_MAX_SENTENCES` | `4` | Sentences per sentence chunk |
| `TOP_K` | `5` | Chunks retrieved per query |
| `OLLAMA_MODEL` | `"llama3.2:1b"` | Local LLM model |

---

## Extending the Project

- **Swap embedding model**: change `EMBEDDING_MODEL` in `config.py` (e.g. `"all-mpnet-base-v2"` for higher quality)
- **Swap LLM**: change `OLLAMA_MODEL` to any model you've pulled (`ollama pull mistral`, etc.)
- **Different disease area**: update `PUBMED_SEARCH_TERM` and re-run `ingest` + `build`
- **Add cross-encoder re-ranking**: insert a `CrossEncoder` pass between retrieval and generation in `pipeline.py`
- **LLM-based faithfulness**: replace token-overlap in `evaluation.py` with an NLI model call
