"""Configuration constants for graph memory system."""

VANILLA_WINDOW_SIZE = 8192
DIVERGENCE_SPLIT_THRESHOLD = 0.22
MIN_CLUSTER_TOKENS_TO_SPLIT = 50
INITIAL_RT_COUNT = 1
MAX_RT_COUNT = 8
PLAUSIBILITY_THRESHOLD = 0.0
GRAPH_COVERAGE_WARNING = 0.70

# Similarity threshold for merging graduating tokens into an existing cluster.
# Higher => more clusters (less merging); lower => fewer clusters (more merging).
MERGE_SIMILARITY_THRESHOLD = 0.95

# Only check divergence/splitting after this many new tokens have been added to a cluster.
SPLIT_CHECK_TOKENS = 200

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BACKBONE_MODEL = "gpt2"

DB_PATH = "graph_memory.db"

# ------------------------------
# Benchmark tuning (speed/scale)
# ------------------------------
BENCHMARK_DEPTHS = [20000, 40000, 60000, 80000, 100000]
BENCHMARK_TAIL_TOKENS = 10000
BENCHMARK_MAX_QUESTIONS = 40
BENCHMARK_CONTEXT_TOKENS = 800

BENCHMARK_WINDOW_TOKENS = 800
BENCHMARK_WINDOW_STRIDE_TOKENS = 2000

BENCHMARK_RAG_CHUNK_TOKENS = 200
BENCHMARK_RAG_TOP_K = 3

BENCHMARK_LLM_BATCH_SIZE = 8

BENCHMARK_EMBED_BATCH_SIZE = 256
BENCHMARK_QUERY_EMBED_BATCH_SIZE = 64

BENCHMARK_GRAPH_MAX_TOKENS = 1200
BENCHMARK_GRAPH_MAX_HOPS = 2
