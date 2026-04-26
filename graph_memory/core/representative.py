"""Representative token election and expansion logic."""

import numpy as np
from typing import List, Tuple
from sklearn.metrics.pairwise import cosine_similarity


def elect_representatives(embeddings: np.ndarray, n_representatives: int) -> List[int]:
    """
    Elect representative token indices using diversity sampling.

    Args:
        embeddings: Token embeddings (n_tokens, embedding_dim)
        n_representatives: Number of representatives to elect

    Returns:
        List of representative indices
    """
    if len(embeddings) <= n_representatives:
        return list(range(len(embeddings)))

    representatives = []
    remaining = set(range(len(embeddings)))

    centroid = embeddings.mean(axis=0)
    distances = np.linalg.norm(embeddings - centroid, axis=1)
    first_idx = int(np.argmin(distances))
    representatives.append(first_idx)
    remaining.remove(first_idx)

    for _ in range(n_representatives - 1):
        if not remaining:
            break

        min_max_similarity = float('inf')
        best_idx = None

        for candidate in remaining:
            candidate_emb = embeddings[candidate:candidate+1]
            rep_embs = embeddings[representatives]
            similarities = cosine_similarity(candidate_emb, rep_embs)[0]
            max_similarity = similarities.max()

            if max_similarity < min_max_similarity:
                min_max_similarity = max_similarity
                best_idx = candidate

        if best_idx is not None:
            representatives.append(best_idx)
            remaining.remove(best_idx)

    return representatives


def match_query_to_representatives(
    query_embedding: np.ndarray,
    representative_embeddings: np.ndarray,
    top_k: int = 3
) -> List[Tuple[int, float]]:
    """
    Match query to representative tokens.

    Args:
        query_embedding: Query embedding (1, embedding_dim)
        representative_embeddings: RT embeddings (n_rts, embedding_dim)
        top_k: Number of top matches to return

    Returns:
        List of (rt_index, similarity_score) tuples
    """
    if len(representative_embeddings) == 0:
        return []

    similarities = cosine_similarity(
        query_embedding.reshape(1, -1),
        representative_embeddings
    )[0]

    top_indices = np.argsort(similarities)[::-1][:top_k]
    return [(int(idx), float(similarities[idx])) for idx in top_indices]


def expand_representatives_to_tokens(
    matched_rt_indices: List[int],
    all_tokens: List[str],
    representative_indices: List[int],
    max_tokens: int = 100
) -> List[str]:
    """
    Expand from matched RTs to raw tokens.

    Args:
        matched_rt_indices: Indices of matched representatives
        all_tokens: All tokens in cluster
        representative_indices: Indices mapping RTs to tokens
        max_tokens: Maximum tokens to return

    Returns:
        Expanded token list
    """
    result = []

    for rt_idx in matched_rt_indices:
        if rt_idx < len(representative_indices):
            token_idx = representative_indices[rt_idx]
            if token_idx < len(all_tokens):
                result.append(all_tokens[token_idx])

    remaining = max_tokens - len(result)
    if remaining > 0:
        for token in all_tokens:
            if token not in result:
                result.append(token)
                if len(result) >= max_tokens:
                    break

    return result[:max_tokens]
