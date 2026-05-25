from pathlib import Path

# Paths
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
EVAL_DIR = ROOT / "eval"
INDEX_DIR = DATA_DIR / "index"

DATA_DIR.mkdir(exist_ok=True)
INDEX_DIR.mkdir(exist_ok=True)

# PubMed ingestion
PUBMED_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PUBMED_EMAIL = "your@email.com"          # NCBI asks for email in requests
PUBMED_SEARCH_TERM = "non-small cell lung cancer treatment"
PUBMED_MAX_RESULTS = 500

# Embeddings
EMBEDDING_MODEL = "all-MiniLM-L6-v2"    # 384-dim, fast, strong quality

# Chunking
FIXED_CHUNK_SIZE = 300                   # characters
FIXED_CHUNK_OVERLAP = 50
SENTENCE_CHUNK_MAX_SENTENCES = 4

# Retrieval
TOP_K = 5
HYBRID_ALPHA = 0.5                       # weight: alpha*dense + (1-alpha)*bm25

# Ollama
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2:1b"             # change to any model you have pulled

# Evaluation
EVAL_QUERY_FILE = EVAL_DIR / "query_set.json"
FAITHFULNESS_OVERLAP_THRESHOLD = 0.15   # min token overlap to count as faithful
