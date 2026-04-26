"""Token graduation from vanilla window to graph memory."""

from __future__ import annotations

from typing import List, Optional

import numpy as np

import config
from core.graph import GraphMemory

try:
    import faiss  # type: ignore

    FAISS_AVAILABLE = True
except ImportError:  # pragma: no cover
    FAISS_AVAILABLE = False


class TokenGraduator:
    """Manages token aging from vanilla window into graph layer."""

    def __init__(self, graph: GraphMemory, embedder):
        """
        Args:
            graph: GraphMemory instance
            embedder: Embedding model for computing token embeddings
        """
        self.graph = graph
        self.embedder = embedder

        self.vanilla_window: List[str] = []
        self.vanilla_embeddings: Optional[np.ndarray] = None  # (n, d) float32

        # Index over cluster centroids for fast nearest-cluster lookup.
        self.cluster_index = None
        self.cluster_id_map: List[str] = []  # Maps index row -> cluster_id
        self._bruteforce_centroids: Optional[np.ndarray] = None  # (m, d) normalized

        self.embedding_dim: Optional[int] = None
        self.inserts_since_rebuild = 0
        self.REBUILD_INTERVAL = 200

    def invalidate_cluster_index(self):
        """Invalidate centroid index (e.g., after cluster splits/removals)."""
        self.cluster_index = None
        self.cluster_id_map = []
        self._bruteforce_centroids = None
        self.inserts_since_rebuild = 0

    def add_tokens_with_embeddings(self, tokens: List[str], embeddings: np.ndarray):
        """
        Add tokens with pre-computed embeddings.

        Args:
            tokens: New tokens
            embeddings: Token embeddings (n, d)
        """
        embeddings_array = np.asarray(embeddings, dtype=np.float32)
        if embeddings_array.ndim == 1:
            embeddings_array = embeddings_array.reshape(1, -1)

        if len(tokens) != int(embeddings_array.shape[0]):
            raise ValueError(f"tokens ({len(tokens)}) and embeddings ({embeddings_array.shape[0]}) length mismatch")

        if embeddings_array.shape[0] == 0:
            return

        self.vanilla_window.extend(tokens)
        if self.vanilla_embeddings is None:
            self.vanilla_embeddings = embeddings_array
        else:
            self.vanilla_embeddings = np.concatenate([self.vanilla_embeddings, embeddings_array], axis=0)

        overflow = len(self.vanilla_window) - int(config.VANILLA_WINDOW_SIZE)
        if overflow > 0:
            self._graduate_tokens(overflow)

    def add_tokens(self, tokens: List[str]):
        """Add new tokens to vanilla window (computes embeddings on-demand)."""
        if not tokens:
            return
        embeddings = np.asarray(self.embedder.encode(tokens), dtype=np.float32)
        self.add_tokens_with_embeddings(tokens, embeddings)

    def _graduate_tokens(self, count: int):
        """Graduate oldest tokens from vanilla window to graph."""
        if count <= 0 or len(self.vanilla_window) == 0:
            return

        count = min(count, len(self.vanilla_window))
        graduating_tokens = self.vanilla_window[:count]

        if self.vanilla_embeddings is None or self.vanilla_embeddings.shape[0] < count:
            graduating_embeddings = np.asarray(self.embedder.encode(graduating_tokens), dtype=np.float32)
            remaining_embeddings = None
        else:
            graduating_embeddings = self.vanilla_embeddings[:count]
            remaining_embeddings = self.vanilla_embeddings[count:]

        self.vanilla_window = self.vanilla_window[count:]
        self.vanilla_embeddings = remaining_embeddings if (remaining_embeddings is not None and remaining_embeddings.shape[0] > 0) else None

        target_cluster = self._find_nearest_cluster(graduating_embeddings)
        updated_cluster_id: Optional[str] = None

        if target_cluster is not None:
            cluster = self.graph.get_cluster(target_cluster)
            if cluster is not None:
                cluster.add_tokens(graduating_tokens, graduating_embeddings)
                updated_cluster_id = target_cluster
            else:
                # Stale ID mapping - rebuild once then fall back to new cluster.
                self._rebuild_cluster_index()
                target_cluster = self._find_nearest_cluster(graduating_embeddings)
                cluster = self.graph.get_cluster(target_cluster) if target_cluster is not None else None
                if cluster is not None:
                    cluster.add_tokens(graduating_tokens, graduating_embeddings)
                    updated_cluster_id = target_cluster

        if updated_cluster_id is None:
            updated_cluster_id = self.graph.add_cluster(graduating_tokens, graduating_embeddings)

        # Only check split on the cluster we just changed.
        split_result = self.graph.split_cluster_if_needed(updated_cluster_id)
        if split_result is not None:
            self.invalidate_cluster_index()

        self.inserts_since_rebuild += 1

    def get_vanilla_window(self) -> List[str]:
        """Get current vanilla window tokens."""
        return self.vanilla_window.copy()

    def get_vanilla_embeddings(self) -> np.ndarray:
        """Get embeddings for vanilla window tokens."""
        if self.vanilla_embeddings is None or self.vanilla_embeddings.shape[0] != len(self.vanilla_window):
            if not self.vanilla_window:
                self.vanilla_embeddings = None
                return np.zeros((0, 0), dtype=np.float32)
            self.vanilla_embeddings = np.asarray(self.embedder.encode(self.vanilla_window), dtype=np.float32)
        return self.vanilla_embeddings

    def force_graduate_all(self):
        """Graduate all tokens from vanilla window to graph."""
        if len(self.vanilla_window) > 0:
            self._graduate_tokens(len(self.vanilla_window))

    def window_size(self) -> int:
        """Get current vanilla window size."""
        return len(self.vanilla_window)

    def is_window_full(self) -> bool:
        """Check if vanilla window is at capacity."""
        return len(self.vanilla_window) >= int(config.VANILLA_WINDOW_SIZE)

    def _rebuild_cluster_index(self):
        """Rebuild centroid index from current clusters."""
        if self.graph.cluster_count() == 0:
            self.cluster_index = None
            self.cluster_id_map = []
            self._bruteforce_centroids = None
            return

        centroids: List[np.ndarray] = []
        new_id_map: List[str] = []
        for cluster_id in self.graph.get_all_cluster_ids():
            cluster = self.graph.get_cluster(cluster_id)
            if cluster is None:
                continue
            centroid = cluster.get_centroid()
            if centroid is None or centroid.size == 0:
                continue
            centroids.append(np.asarray(centroid, dtype=np.float32))
            new_id_map.append(cluster_id)

        if not centroids:
            self.cluster_index = None
            self.cluster_id_map = []
            self._bruteforce_centroids = None
            return

        centroid_matrix = np.stack(centroids, axis=0).astype(np.float32)
        if self.embedding_dim is None:
            self.embedding_dim = int(centroid_matrix.shape[1])

        # Normalize once; cosine similarity via dot product.
        centroid_matrix = centroid_matrix / (np.linalg.norm(centroid_matrix, axis=1, keepdims=True) + 1e-8)

        if FAISS_AVAILABLE:
            self.cluster_index = faiss.IndexFlatIP(self.embedding_dim)
            self.cluster_index.add(centroid_matrix)
            self._bruteforce_centroids = None
        else:
            self.cluster_index = None
            self._bruteforce_centroids = centroid_matrix

        self.cluster_id_map = new_id_map
        self.inserts_since_rebuild = 0

    def _find_nearest_cluster(self, embeddings: np.ndarray, threshold: Optional[float] = None) -> Optional[str]:
        """Find nearest cluster for graduating embeddings."""
        if self.graph.cluster_count() == 0:
            return None

        if threshold is None:
            threshold = float(getattr(config, "MERGE_SIMILARITY_THRESHOLD", 0.7))

        embeddings_array = np.asarray(embeddings, dtype=np.float32)
        if embeddings_array.ndim == 1:
            embeddings_array = embeddings_array.reshape(1, -1)
        if embeddings_array.shape[0] == 0:
            return None

        centroid = embeddings_array.mean(axis=0, dtype=np.float32)
        if not np.all(np.isfinite(centroid)):
            return None

        q = centroid.reshape(1, -1)
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)

        # Lazy rebuild if stale.
        if (self.cluster_index is None and self._bruteforce_centroids is None) or self.inserts_since_rebuild >= self.REBUILD_INTERVAL:
            self._rebuild_cluster_index()

        if not self.cluster_id_map:
            return None

        if FAISS_AVAILABLE and self.cluster_index is not None:
            sims, idxs = self.cluster_index.search(q.astype(np.float32), k=1)
            best_sim = float(sims[0][0])
            best_idx = int(idxs[0][0])
        else:
            if self._bruteforce_centroids is None or self._bruteforce_centroids.shape[0] == 0:
                return None
            sims = (self._bruteforce_centroids @ q.T).reshape(-1)
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])

        if best_sim < threshold:
            return None

        candidate_id = self.cluster_id_map[best_idx]
        return candidate_id if self.graph.get_cluster(candidate_id) is not None else None
