"""Sector plausibility testing before activation."""

import numpy as np
from typing import List, Tuple
from core.graph import GraphMemory
from core.retrieval import GraphRetriever
import config


class SectorValidator:
    """Tests sectors before activation using vanilla attention probe."""

    def __init__(self, graph: GraphMemory, retriever: GraphRetriever, embedder):
        """
        Initialize validator.

        Args:
            graph: GraphMemory instance
            retriever: GraphRetriever instance
            embedder: Embedding model
        """
        self.graph = graph
        self.retriever = retriever
        self.embedder = embedder

    def validate_sector(
        self,
        cluster_id: str,
        test_queries: List[str]
    ) -> Tuple[bool, float]:
        """
        Validate sector by comparing graph retrieval vs vanilla attention.

        Args:
            cluster_id: Cluster to validate
            test_queries: List of test query strings

        Returns:
            Tuple of (passed, agreement_score)
        """
        cluster = self.graph.get_cluster(cluster_id)
        if not cluster:
            return False, 0.0

        agreements = []

        for query in test_queries:
            query_embedding = np.array(self.embedder.encode([query])[0])

            graph_tokens = self.retriever.retrieve(
                query_embedding,
                max_tokens=50,
                max_clusters=1,
                allowed_cluster_ids={cluster_id}
            )

            vanilla_tokens = self._vanilla_retrieve(
                query_embedding,
                cluster.tokens,
                cluster.embeddings,
                max_tokens=50
            )

            agreement = self._compute_agreement(graph_tokens, vanilla_tokens)
            agreements.append(agreement)

        avg_agreement = np.mean(agreements) if agreements else 0.0
        passed = avg_agreement >= config.PLAUSIBILITY_THRESHOLD

        return passed, float(avg_agreement)

    def _vanilla_retrieve(
        self,
        query_embedding: np.ndarray,
        tokens: List[str],
        embeddings: np.ndarray,
        max_tokens: int
    ) -> List[str]:
        """
        Vanilla attention-based retrieval.

        Args:
            query_embedding: Query embedding
            tokens: All tokens
            embeddings: Token embeddings
            max_tokens: Max tokens to return

        Returns:
            Retrieved tokens
        """
        from sklearn.metrics.pairwise import cosine_similarity

        similarities = cosine_similarity(
            query_embedding.reshape(1, -1),
            embeddings
        )[0]

        # Take a few best-matching "seed" tokens, then expand to local windows
        # so comparison is closer to graph's windowed expansion.
        seed_count = min(3, max_tokens, len(tokens))
        seed_indices = np.argsort(similarities)[::-1][:seed_count]

        window_radius = 16
        selected = []
        selected_set = set()
        for idx in seed_indices:
            start = max(0, int(idx) - window_radius)
            end = min(len(tokens), int(idx) + window_radius + 1)
            for i in range(start, end):
                if i in selected_set:
                    continue
                selected.append(tokens[i])
                selected_set.add(i)
                if len(selected) >= max_tokens:
                    return selected[:max_tokens]

        # If still under budget, fill with remaining top-similarity tokens.
        top_indices = np.argsort(similarities)[::-1]
        for idx in top_indices:
            i = int(idx)
            if i in selected_set:
                continue
            selected.append(tokens[i])
            selected_set.add(i)
            if len(selected) >= max_tokens:
                break

        return selected[:max_tokens]

    def _compute_agreement(self, tokens_a: List[str], tokens_b: List[str]) -> float:
        """
        Compute agreement between two token lists.

        Args:
            tokens_a: First token list
            tokens_b: Second token list

        Returns:
            Agreement ratio (0-1)
        """
        if not tokens_a or not tokens_b:
            return 0.0

        set_a = set(tokens_a)
        set_b = set(tokens_b)

        intersection = len(set_a & set_b)
        if intersection == 0:
            return 0.0

        precision = intersection / len(set_a) if set_a else 0.0
        recall = intersection / len(set_b) if set_b else 0.0
        if precision + recall == 0.0:
            return 0.0

        # F1 is less harsh than Jaccard when graph retrieval includes extra context.
        return 2 * precision * recall / (precision + recall)

    def batch_validate(self, cluster_ids: List[str]) -> dict:
        """
        Validate multiple sectors.

        Args:
            cluster_ids: List of cluster IDs to validate

        Returns:
            Dict mapping cluster_id to (passed, score)
        """
        results = {}

        for cluster_id in cluster_ids:
            cluster = self.graph.get_cluster(cluster_id)
            if not cluster:
                continue

            test_queries = self._generate_test_queries(cluster)
            passed, score = self.validate_sector(cluster_id, test_queries)
            results[cluster_id] = (passed, score)

        return results

    def _generate_test_queries(self, cluster) -> List[str]:
        """
        Generate synthetic test queries from cluster tokens.

        Args:
            cluster: Cluster to generate queries for

        Returns:
            List of test query strings
        """
        rt_tokens = cluster.get_representative_tokens()[:3]
        queries = []

        templates = [
            "What is the relationship between {} and the surrounding context?",
            "How does {} connect to other concepts in this section?",
            "Explain the significance of {} in this document."
        ]

        for token in rt_tokens:
            template = templates[len(queries) % len(templates)]
            queries.append(template.format(token))

        return queries
