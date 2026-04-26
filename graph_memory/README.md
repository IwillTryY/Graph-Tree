# Graph Memory Architecture — Proof of Concept

Long-context memory system that sits on top of a pretrained language model. Proves graph-based memory retrieval outperforms vanilla attention on long-context QA tasks.

## Architecture

Two components:

1. **Vanilla attention window** — Fixed 8k tokens, full attention, never compressed
2. **Graph memory layer** — Handles everything beyond 8k

Tokens age out of 8k window and graduate into graph memory. Each cluster elects representative tokens (RTs) as gateways to underlying tokens.

### Graph Memory Layer

- NetworkX graph where each node is a cluster
- Clusters split based on divergence (embedding variance threshold)
- k-means with k=2 finds fault line when variance exceeds threshold
- Retrieval queries RT embeddings, follows edges, returns relevant raw tokens

### Sector Validation

Before activation, clusters pass plausibility test. Vanilla attention probe compares against graph retrieval. Agreement below 85% keeps sector pending with vanilla fallback.

### Model Backbone

Gemma 2B via Hugging Face in Flax format for JAX/TPU compatibility. Graph memory layer is external, feeding retrieved context into model's native 8k window.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run Benchmark

```bash
python main.py
```

Runs 50k token document with 20 questions. Compares baseline (naive truncation) vs graph memory system. Outputs accuracy, latency, and graph statistics.

### Interactive Demo

```bash
python main.py demo
```

Ingest document and ask questions interactively.

## Configuration

Edit `config.py` for tunable thresholds:

- `VANILLA_WINDOW_SIZE` — 8192 tokens
- `DIVERGENCE_SPLIT_THRESHOLD` — 0.35
- `MIN_CLUSTER_TOKENS_TO_SPLIT` — 50
- `INITIAL_RT_COUNT` — 1
- `MAX_RT_COUNT` — 8
- `PLAUSIBILITY_THRESHOLD` — 0.85
- `GRAPH_COVERAGE_WARNING` — 0.70

## File Structure

```
graph_memory/
  core/
    graph.py          # NetworkX graph, node/edge management
    cluster.py        # Cluster class, divergence detection, splitting
    representative.py # RT election, RT-to-raw-token expansion
    retrieval.py      # Query, edge traversal, context assembly
    graduation.py     # 8k boundary management, token aging
  validation/
    sector_test.py    # Pre-activation plausibility testing
    health.py         # Coverage ratio tracking, sector states
  storage/
    db.py             # SQLite persistence layer
  model/
    backbone.py       # Gemma 2B wrapper, 8k vanilla window
    inference.py      # Full inference pipeline with graph retrieval
  benchmark/
    experiment.py     # 50k document QA benchmark
    scoring.py        # Answer correctness evaluation
  config.py           # All tunable thresholds
  main.py             # Entry point
```

## Success Metrics

Primary: Graph memory answers more long-context questions correctly than baseline.

Secondary: Lower token cost per query, stable latency regardless of document length.

## Notes

- No training. No model modification. Entire contribution is memory layer.
- Each file under 300 lines.
- SQLite persistence for graph across sessions.
- Embeddings via sentence-transformers (all-MiniLM-L6-v2) on CPU.
