
# Human Version, below this will be the scientific/technical version.

Ok, so the idea of this codebase is to build a proof of concept for 
graph-based memory retrieval for AI. The main motivation for this 
is that AI models nowadays seem to require SO MUCH VRAM TO HANDLE LONG CONTEXTS, that it becomes impractical to use them. As one of the
people facing this issue (as a user of an Acer Nitro 5 with 4GB of VRAM), I wanted to find a way to solve this issue, or at least 
give someone else the tools they need to solve it.

How this works.

So we all know TREES right? Those brown and green things that stick 
out of the ground? basically kind of like that, but instead of leaves and branches, we have clusters of tokens. Clusters are formed by groups of tokens that are similar to one another, then they elect representative tokens, that act as summarizers and gateways to their respective clusters. When the model wants to retrieve info from the graph memory, it asks the RTs, and they give them the tokens in their cluster. This way, hopefully we don't need 10000GB of VRAM to run a 2B parameter model on a 5K token document. 

THIS IS STILL ONLY A WORK IN PROGRESS.


## Results (Proof of Concept)

Baseline (Naive Truncation): 0% accuracy
Graph Memory System: 20% accuracy
Accuracy Delta: +20%
Latency: 3.22x (acceptable tradeoff for accuracy-critical tasks)
Clusters: 203 | Coverage: 70%

Full benchmark at 20k-40k-60k token depths pending compute access.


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
