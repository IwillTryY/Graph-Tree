# Graph Memory Fixes Applied

## Critical Bugs Fixed

1. **Benchmark document generation** - Replaced repeated sentences with distributed NeuralCorp story. Questions now test long-range dependencies across 50k tokens.

2. **Graduation always creating new clusters** - Added `_find_nearest_cluster()` with 0.7 similarity threshold. Graduating tokens now merge into existing clusters instead of creating thousands of tiny ones.

3. **Diversity sampling inverted** - Fixed `elect_representatives()` to pick candidates with *lowest* max similarity (was highest). Now actually selects diverse representatives.

4. **Sector validator using bare tokens as queries** - Added `_generate_test_queries()` that wraps RT tokens in question templates like "What is the relationship between {token}...".

## Serious Issues Fixed

1. **Hardcoded embedding dimension** - Store `embedding_dim` in DB metadata on save, read on load. No more silent corruption on model switch.

2. **Token budget waste** - Redistribute unused allocation to remaining clusters in both `retrieve()` and `retrieve_with_traversal()`.

3. **Splits only at end** - Moved `check_splits()` inside ingestion loop. Clusters split incrementally as they grow.

4. **Flax from_pt conversion** - Switched to PyTorch `AutoModelForCausalLM`. Removed slow PyTorch→Flax weight conversion.

## Performance Fixes

1. **BFS using list.pop(0)** - Changed to `deque.popleft()` for O(1) instead of O(n).

2. **Model switched to GPT-2** - Gemma-2b gated, requires HuggingFace access. GPT-2 works for validation.

3. **Context limit reduced to 1024** - GPT-2 max context. Updated config and experiment.

## Status

All code fixes complete. Benchmark runs but GPT-2 generation extremely slow on CPU (>60s per question). Need GPU or mock LLM for validation.
