"""Cluster management with divergence-based splitting."""

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from typing import List, Tuple, Optional
import config


class Cluster:
    """Represents a cluster of tokens with representative embeddings."""

    _RT_REELECT_MIN_DELTA = 400
    _RT_SAMPLE_SIZE = 1024
    _VARIANCE_SAMPLE_SIZE = 512

    def __init__(self, cluster_id: str, tokens: List[str], embeddings: np.ndarray):
        """
        Initialize cluster.

        Args:
            cluster_id: Unique identifier
            tokens: Raw tokens in this cluster
            embeddings: Token embeddings (n_tokens, embedding_dim)
        """
        self.cluster_id = cluster_id
        self.tokens = tokens
        self.embeddings = embeddings
        self._centroid = self._compute_centroid()
        self.representative_indices = self._elect_representatives()
        self._last_rt_election_size = len(self.tokens)
        self._last_elected_rt_count = len(self.representative_indices)
        self._tokens_since_split_check = len(self.tokens)
        self.confidence = 1.0
        self.access_count = 0
        self.creation_time = 0

    def _desired_rt_count(self) -> int:
        if len(self.tokens) < config.MIN_CLUSTER_TOKENS_TO_SPLIT:
            return config.INITIAL_RT_COUNT
        return min(
            config.MAX_RT_COUNT,
            config.INITIAL_RT_COUNT + len(self.tokens) // 100
        )

    def _compute_centroid(self) -> np.ndarray:
        if self.embeddings is None or len(self.embeddings) == 0:
            return np.zeros((0,), dtype=np.float32)
        return np.asarray(self.embeddings.mean(axis=0), dtype=np.float32)

    def get_centroid(self) -> np.ndarray:
        """Get cached centroid for this cluster."""
        if self._centroid is None or self._centroid.size == 0:
            self._centroid = self._compute_centroid()
        return self._centroid

    def _elect_representatives(self) -> List[int]:
        """Elect representative token indices based on cluster maturity."""
        rt_count = self._desired_rt_count()

        if len(self.tokens) <= rt_count:
            return list(range(len(self.tokens)))

        n_tokens = len(self.tokens)
        if rt_count == 1:
            centroid = self.get_centroid()
            distances = np.linalg.norm(self.embeddings - centroid, axis=1)
            return [int(np.argmin(distances))]

        if rt_count == 2:
            centroid = self.get_centroid()
            distances = np.linalg.norm(self.embeddings - centroid, axis=1)
            first = int(np.argmin(distances))
            second = int(np.argmax(np.linalg.norm(self.embeddings - self.embeddings[first], axis=1)))
            if second == first:
                second = int((first + (n_tokens // 2)) % n_tokens)
            return [first, second]

        if n_tokens > self._RT_SAMPLE_SIZE:
            step = max(1, n_tokens // self._RT_SAMPLE_SIZE)
            sample_indices = np.arange(0, n_tokens, step)[:self._RT_SAMPLE_SIZE]
            sample_embeddings = self.embeddings[sample_indices]
        else:
            sample_indices = np.arange(0, n_tokens)
            sample_embeddings = self.embeddings

        if n_tokens >= 2000:
            kmeans = MiniBatchKMeans(
                n_clusters=rt_count,
                random_state=42,
                n_init=3,
                batch_size=1024,
                max_iter=100
            )
        else:
            kmeans = KMeans(n_clusters=rt_count, random_state=42, n_init=10)

        kmeans.fit(sample_embeddings)

        representatives = []
        for i in range(rt_count):
            cluster_mask = kmeans.labels_ == i
            if not np.any(cluster_mask):
                continue
            cluster_embeddings = sample_embeddings[cluster_mask]
            cluster_indices = sample_indices[np.where(cluster_mask)[0]]

            centroid = kmeans.cluster_centers_[i]
            distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
            closest_idx = cluster_indices[np.argmin(distances)]
            representatives.append(closest_idx)

        if len(representatives) == 0:
            # Fallback: pick evenly spaced representatives.
            stride = max(1, n_tokens // rt_count)
            representatives = list(range(0, n_tokens, stride))[:rt_count]

        return representatives

    def get_representative_embeddings(self) -> np.ndarray:
        """Get embeddings of representative tokens."""
        return self.embeddings[self.representative_indices]

    def get_representative_tokens(self) -> List[str]:
        """Get representative tokens."""
        return [self.tokens[i] for i in self.representative_indices]

    def compute_variance(self) -> float:
        if len(self.embeddings) < 2:
            return 0.0
        centroid = self.get_centroid()
        embeddings = self.embeddings
        n = embeddings.shape[0]
        if n > self._VARIANCE_SAMPLE_SIZE:
            step = max(1, n // self._VARIANCE_SAMPLE_SIZE)
            embeddings = embeddings[::step][:self._VARIANCE_SAMPLE_SIZE]
        distances = np.linalg.norm(embeddings - centroid, axis=1)
        return float(np.mean(distances))

    def should_split(self) -> bool:
        """Check if cluster should split based on divergence."""
        if len(self.tokens) < config.MIN_CLUSTER_TOKENS_TO_SPLIT:
            return False

        interval = int(getattr(config, "SPLIT_CHECK_TOKENS", 200))
        if interval > 0 and self._tokens_since_split_check < interval:
            return False
        self._tokens_since_split_check = 0

        variance = self.compute_variance()
        return variance > config.DIVERGENCE_SPLIT_THRESHOLD

    def split(self) -> Tuple[Optional['Cluster'], Optional['Cluster']]:
        """
        Split cluster into two using k-means.

        Returns:
            Tuple of two new clusters, or (None, None) if split fails
        """
        if not self.should_split():
            return None, None

        embeddings = np.asarray(self.embeddings)
        n = embeddings.shape[0]

        if n >= 5000:
            # Fit on a sample for speed, then assign all points to nearest center.
            sample_size = min(4096, n)
            step = max(1, n // sample_size)
            sample_embeddings = embeddings[::step][:sample_size]

            kmeans = MiniBatchKMeans(
                n_clusters=2,
                random_state=42,
                n_init=3,
                batch_size=1024,
                max_iter=100
            )
            kmeans.fit(sample_embeddings)

            centers = kmeans.cluster_centers_
            # Assign all embeddings to nearest center (squared L2 distance).
            d0 = np.sum((embeddings - centers[0]) ** 2, axis=1)
            d1 = np.sum((embeddings - centers[1]) ** 2, axis=1)
            labels = (d1 < d0).astype(int)
        else:
            kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
            labels = kmeans.fit_predict(embeddings)

        mask_0 = labels == 0
        mask_1 = labels == 1

        if np.sum(mask_0) < 2 or np.sum(mask_1) < 2:
            return None, None

        tokens_0 = [t for i, t in enumerate(self.tokens) if mask_0[i]]
        tokens_1 = [t for i, t in enumerate(self.tokens) if mask_1[i]]
        embeddings_0 = embeddings[mask_0]
        embeddings_1 = embeddings[mask_1]

        cluster_0 = Cluster(f"{self.cluster_id}_0", tokens_0, embeddings_0)
        cluster_1 = Cluster(f"{self.cluster_id}_1", tokens_1, embeddings_1)

        return cluster_0, cluster_1

    def add_tokens(self, new_tokens: List[str], new_embeddings: np.ndarray):
        """
        Add tokens to existing cluster.

        Args:
            new_tokens: Tokens to add
            new_embeddings: Embeddings for new tokens
        """
        new_embeddings_array = np.asarray(new_embeddings)
        if new_embeddings_array.ndim == 1:
            new_embeddings_array = new_embeddings_array.reshape(1, -1)

        old_count = len(self.tokens)
        self.tokens.extend(new_tokens)
        self.embeddings = np.vstack([self.embeddings, new_embeddings_array])
        self._tokens_since_split_check += len(new_tokens)

        # Update centroid incrementally to avoid O(n) recompute.
        new_count = len(self.tokens)
        if old_count <= 0:
            self._centroid = np.asarray(new_embeddings_array.mean(axis=0), dtype=np.float32)
        else:
            old_centroid = self.get_centroid()
            summed = (old_centroid * old_count) + new_embeddings_array.sum(axis=0)
            self._centroid = np.asarray(summed / new_count, dtype=np.float32)

        desired_rt_count = self._desired_rt_count()
        need_reelect = (
            desired_rt_count != self._last_elected_rt_count
            or (new_count - self._last_rt_election_size) >= self._RT_REELECT_MIN_DELTA
        )
        if need_reelect:
            self.representative_indices = self._elect_representatives()
            self._last_rt_election_size = new_count
            self._last_elected_rt_count = len(self.representative_indices)

    def expand_from_representatives(
        self,
        query_rt_indices: List[int],
        max_tokens: int = 100,
        window_radius: int = 16
    ) -> List[str]:
        """
        Expand from representative tokens to raw tokens.

        Args:
            query_rt_indices: Indices of matched representatives
            max_tokens: Maximum tokens to return
            window_radius: Tokens to include on each side of a matched representative

        Returns:
            List of raw tokens
        """
        self.access_count += 1

        if not query_rt_indices:
            return self.tokens[:max_tokens]

        selected_indices: List[int] = []
        selected_set = set()

        # Prefer contiguous windows around matched representatives so the model
        # sees interpretable phrases instead of isolated bag-of-words tokens.
        for rt_idx in query_rt_indices:
            if rt_idx >= len(self.representative_indices):
                continue

            center_idx = self.representative_indices[rt_idx]
            if center_idx < 0 or center_idx >= len(self.tokens):
                continue

            start = max(0, center_idx - window_radius)
            end = min(len(self.tokens), center_idx + window_radius + 1)

            for i in range(start, end):
                if i in selected_set:
                    continue
                selected_indices.append(i)
                selected_set.add(i)
                if len(selected_indices) >= max_tokens:
                    return [self.tokens[i] for i in selected_indices[:max_tokens]]

        # If there's remaining budget, fill deterministically in original order.
        for i in range(len(self.tokens)):
            if i in selected_set:
                continue
            selected_indices.append(i)
            if len(selected_indices) >= max_tokens:
                break

        return [self.tokens[i] for i in selected_indices[:max_tokens]]
