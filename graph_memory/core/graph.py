"""NetworkX graph wrapper for cluster management."""

import networkx as nx
from typing import Dict, List, Optional, Tuple
from core.cluster import Cluster
import numpy as np


class GraphMemory:
    """Manages cluster graph with NetworkX."""

    def __init__(self):
        """Initialize empty graph."""
        self.graph = nx.Graph()
        self.clusters: Dict[str, Cluster] = {}
        self.next_cluster_id = 0

    def add_cluster(self, tokens: List[str], embeddings: np.ndarray) -> str:
        """
        Add new cluster to graph.

        Args:
            tokens: Raw tokens
            embeddings: Token embeddings

        Returns:
            Cluster ID
        """
        cluster_id = f"c{self.next_cluster_id}"
        self.next_cluster_id += 1

        cluster = Cluster(cluster_id, tokens, embeddings)
        self.clusters[cluster_id] = cluster
        self.graph.add_node(cluster_id, cluster=cluster)

        return cluster_id

    def add_edge(self, cluster_id_1: str, cluster_id_2: str, weight: float = 1.0):
        """
        Add edge between clusters.

        Args:
            cluster_id_1: First cluster
            cluster_id_2: Second cluster
            weight: Edge weight (relationship strength)
        """
        self.graph.add_edge(cluster_id_1, cluster_id_2, weight=weight)

    def get_cluster(self, cluster_id: str) -> Optional[Cluster]:
        """Get cluster by ID."""
        return self.clusters.get(cluster_id)

    def split_cluster(self, cluster_id: str) -> Tuple[Optional[str], Optional[str]]:
        """
        Split cluster if divergence threshold exceeded.

        Args:
            cluster_id: Cluster to split

        Returns:
            Tuple of new cluster IDs, or (None, None) if no split
        """
        cluster = self.clusters.get(cluster_id)
        if not cluster:
            return None, None

        new_0, new_1 = cluster.split()
        if not new_0 or not new_1:
            return None, None

        neighbors = list(self.graph.neighbors(cluster_id))
        self.graph.remove_node(cluster_id)
        del self.clusters[cluster_id]

        id_0 = self.add_cluster(new_0.tokens, new_0.embeddings)
        id_1 = self.add_cluster(new_1.tokens, new_1.embeddings)

        self.add_edge(id_0, id_1, weight=0.5)

        for neighbor in neighbors:
            self.add_edge(id_0, neighbor, weight=0.7)
            self.add_edge(id_1, neighbor, weight=0.7)

        return id_0, id_1

    def split_cluster_if_needed(self, cluster_id: str) -> Optional[Tuple[str, str, str]]:
        """
        Check and split a single cluster if divergence threshold is exceeded.

        Returns:
            (old_id, new_id_0, new_id_1) if a split happened, else None.
        """
        cluster = self.clusters.get(cluster_id)
        if not cluster:
            return None

        if not cluster.should_split():
            return None

        id_0, id_1 = self.split_cluster(cluster_id)
        if not id_0 or not id_1:
            return None
        return (cluster_id, id_0, id_1)

    def get_neighbors(self, cluster_id: str) -> List[str]:
        """Get neighboring cluster IDs."""
        if cluster_id not in self.graph:
            return []
        return list(self.graph.neighbors(cluster_id))

    def get_edge_weight(self, cluster_id_1: str, cluster_id_2: str) -> float:
        """Get edge weight between clusters."""
        if not self.graph.has_edge(cluster_id_1, cluster_id_2):
            return 0.0
        return self.graph[cluster_id_1][cluster_id_2].get('weight', 1.0)

    def check_splits(self) -> List[Tuple[str, str, str]]:
        """
        Check all clusters for split conditions.

        Returns:
            List of (old_id, new_id_0, new_id_1) tuples
        """
        splits = []
        cluster_ids = list(self.clusters.keys())

        for cluster_id in cluster_ids:
            cluster = self.clusters.get(cluster_id)
            if cluster and cluster.should_split():
                id_0, id_1 = self.split_cluster(cluster_id)
                if id_0 and id_1:
                    splits.append((cluster_id, id_0, id_1))

        return splits

    def get_all_cluster_ids(self) -> List[str]:
        """Get all cluster IDs in graph."""
        return list(self.clusters.keys())

    def cluster_count(self) -> int:
        """Get total number of clusters."""
        return len(self.clusters)
