"""Query and retrieval logic for graph memory."""

import numpy as np
from typing import List, Tuple, Optional, Set
from collections import deque
from core.graph import GraphMemory
from core.representative import match_query_to_representatives

try:
    import faiss  # type: ignore

    FAISS_AVAILABLE = True
except ImportError:  # pragma: no cover
    FAISS_AVAILABLE = False


class GraphRetriever:
    """Handles query and context assembly from graph memory."""

    def __init__(self, graph: GraphMemory):
        self.graph = graph
        self.rt_index = None       # FAISS index over all RT embeddings
        self.rt_cluster_map = []   # Maps FAISS index row -> cluster_id
        self._rt_matrix = None     # (n_rts, d) normalized float32 for bruteforce
        self.embedding_dim = None
        self.index_dirty = True

    def invalidate_index(self):
        """Mark index as needing rebuild."""
        self.index_dirty = True

    def _rebuild_rt_index(self):
        """Build FAISS index over all representative token embeddings."""
        all_rts = []
        all_cids = []

        for cluster_id in self.graph.get_all_cluster_ids():
            cluster = self.graph.get_cluster(cluster_id)
            if not cluster:
                continue
            rt_embs = cluster.get_representative_embeddings()
            if len(rt_embs) == 0:
                continue
            for emb in rt_embs:
                all_rts.append(emb)
                all_cids.append(cluster_id)

        if not all_rts:
            self.rt_index = None
            self.rt_cluster_map = []
            self._rt_matrix = None
            return

        all_rts = np.array(all_rts).astype('float32')
        if self.embedding_dim is None:
            self.embedding_dim = all_rts.shape[1]

        # Normalize once; cosine similarity via dot product.
        all_rts = all_rts / (np.linalg.norm(all_rts, axis=1, keepdims=True) + 1e-8)

        if FAISS_AVAILABLE:
            self.rt_index = faiss.IndexFlatIP(self.embedding_dim)
            self.rt_index.add(all_rts)
            self._rt_matrix = None
        else:
            self.rt_index = None
            self._rt_matrix = all_rts

        self.rt_cluster_map = all_cids
        self.index_dirty = False

    def _top_clusters_faiss(self, query_embedding: np.ndarray, top_k: int) -> List[Tuple[str, float]]:
        """Use FAISS to find top-k clusters by RT similarity."""
        if self.index_dirty or (self.rt_index is None and self._rt_matrix is None):
            self._rebuild_rt_index()

        if self.rt_index is None and self._rt_matrix is None:
            return []

        q = query_embedding.astype('float32').reshape(1, -1)
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)

        if self.rt_index is not None:
            k = min(top_k * 3, self.rt_index.ntotal)  # Over-fetch for dedup
            similarities, indices = self.rt_index.search(q, k=k)
            sims = similarities[0]
            idxs = indices[0]
        else:
            # Bruteforce fallback
            sims_all = (self._rt_matrix @ q.T).reshape(-1)
            k = min(top_k * 3, sims_all.shape[0])
            if k <= 0:
                return []
            top = np.argpartition(-sims_all, kth=k - 1)[:k]
            top = top[np.argsort(-sims_all[top])]
            sims = sims_all[top]
            idxs = top

        # Deduplicate: best score per cluster
        seen = {}
        for sim, idx in zip(sims, idxs):
            if idx < 0:
                continue
            cid = self.rt_cluster_map[idx]
            if cid not in seen or sim > seen[cid]:
                seen[cid] = float(sim)

        scored = sorted(seen.items(), key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def rank_clusters(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Tuple[str, float]]:
        """Return top clusters by RT similarity (no retrieval/expansion)."""
        return self._top_clusters_faiss(query_embedding, top_k=top_k)

    def retrieve(
        self,
        query_embedding: np.ndarray,
        max_tokens: int = 500,
        max_clusters: int = 5,
        allowed_cluster_ids: Optional[Set[str]] = None
    ) -> List[str]:
        top_clusters = self._top_clusters_faiss(query_embedding, top_k=max_clusters)

        if not top_clusters:
            return []

        retrieved_tokens = []
        remaining_budget = max_tokens

        for idx, (cluster_id, _) in enumerate(top_clusters):
            if remaining_budget <= 0:
                break

            if allowed_cluster_ids is not None and cluster_id not in allowed_cluster_ids:
                continue

            cluster = self.graph.get_cluster(cluster_id)
            if not cluster:
                continue

            tokens_per_cluster = remaining_budget // (len(top_clusters) - idx)
            rt_embeddings = cluster.get_representative_embeddings()
            matches = match_query_to_representatives(query_embedding, rt_embeddings, top_k=3)
            matched_indices = [i for i, _ in matches]
            tokens = cluster.expand_from_representatives(matched_indices, max_tokens=tokens_per_cluster)
            retrieved_tokens.extend(tokens)
            remaining_budget -= len(tokens)

        return retrieved_tokens[:max_tokens]

    def retrieve_with_traversal(
        self,
        query_embedding: np.ndarray,
        max_tokens: int = 500,
        max_hops: int = 2,
        allowed_cluster_ids: Optional[Set[str]] = None
    ) -> List[str]:
        seed_clusters = [cid for cid, _ in self._top_clusters_faiss(query_embedding, top_k=3)]

        if not seed_clusters:
            return []

        visited = set()
        to_visit = deque([(cid, 0) for cid in seed_clusters])
        cluster_priority = []

        while to_visit:
            cluster_id, depth = to_visit.popleft()

            if cluster_id in visited or depth > max_hops:
                continue

            visited.add(cluster_id)
            cluster = self.graph.get_cluster(cluster_id)
            if not cluster:
                continue

            if allowed_cluster_ids is not None and cluster_id not in allowed_cluster_ids:
                # Still traverse neighbors, but don't score/retrieve from this cluster.
                if depth < max_hops:
                    for neighbor in self.graph.get_neighbors(cluster_id):
                        if neighbor not in visited:
                            to_visit.append((neighbor, depth + 1))
                continue

            rt_embeddings = cluster.get_representative_embeddings()
            if len(rt_embeddings) > 0:
                # Vectorized: single matrix multiply instead of loop
                q = query_embedding.astype('float32').reshape(1, -1)
                rts = rt_embeddings.astype('float32')
                norms_q = np.linalg.norm(q)
                norms_r = np.linalg.norm(rts, axis=1, keepdims=True)
                score = float((q @ rts.T / (norms_q * norms_r.T + 1e-8)).max()) / (depth + 1)
                cluster_priority.append((cluster_id, score))

            if depth < max_hops:
                for neighbor in self.graph.get_neighbors(cluster_id):
                    if neighbor not in visited:
                        to_visit.append((neighbor, depth + 1))

        cluster_priority.sort(key=lambda x: x[1], reverse=True)

        retrieved_tokens = []
        remaining_budget = max_tokens

        for idx, (cluster_id, _) in enumerate(cluster_priority):
            if remaining_budget <= 0:
                break

            if allowed_cluster_ids is not None and cluster_id not in allowed_cluster_ids:
                continue

            cluster = self.graph.get_cluster(cluster_id)
            if not cluster:
                continue

            tokens_per_cluster = remaining_budget // (len(cluster_priority) - idx)
            rt_embeddings = cluster.get_representative_embeddings()
            matches = match_query_to_representatives(query_embedding, rt_embeddings, top_k=2)
            matched_indices = [i for i, _ in matches]
            tokens = cluster.expand_from_representatives(matched_indices, max_tokens=tokens_per_cluster)
            retrieved_tokens.extend(tokens)
            remaining_budget -= len(tokens)

        return retrieved_tokens[:max_tokens]
