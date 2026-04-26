"""Full inference pipeline combining vanilla window and graph retrieval."""

from typing import List
from sentence_transformers import SentenceTransformer
import numpy as np

from core.graph import GraphMemory
from core.retrieval import GraphRetriever
from core.graduation import TokenGraduator
from model.backbone import GemmaBackbone
from validation.health import HealthMonitor, SectorState
from validation.sector_test import SectorValidator
import config


class GraphMemoryInference:
    """Complete inference system with graph memory."""

    def __init__(self):
        """Initialize all components."""
        self.embedder = SentenceTransformer(config.EMBEDDING_MODEL)
        self.backbone = GemmaBackbone()
        self.reset_memory()

    def reset_memory(self) -> None:
        """
        Reset all runtime state (graph/clusters/sectors), while keeping heavyweight
        models (embedder/backbone) loaded for benchmark speed.
        """
        self.graph = GraphMemory()
        self.retriever = GraphRetriever(self.graph)
        self.graduator = TokenGraduator(self.graph, self.embedder)
        self.health = HealthMonitor(self.graph)
        self.validator = SectorValidator(self.graph, self.retriever, self.embedder)

    def ingest_document(self, text: str, chunk_size: int = 100):
        """
        Ingest document into memory system.

        Args:
            text: Document text
            chunk_size: Tokens per chunk
        """
        print("[DEBUG] Embedding document once...", flush=True)
        tokens = text.split()

        # Batch embed all tokens upfront
        all_embeddings = self.embedder.encode(
            tokens,
            show_progress_bar=True,
            batch_size=int(getattr(config, "BENCHMARK_EMBED_BATCH_SIZE", 256)),
        )
        all_embeddings = np.array(all_embeddings)
        self.ingest_tokens_with_embeddings(tokens, all_embeddings, chunk_size=chunk_size)

    def ingest_tokens_with_embeddings(self, tokens: List[str], all_embeddings: np.ndarray, chunk_size: int = 100):
        """
        Ingest pre-tokenized text with pre-computed token embeddings.

        Args:
            tokens: Token list
            all_embeddings: Embeddings aligned with tokens (n, d)
            chunk_size: Tokens per chunk
        """
        print("[DEBUG] Building graph...", flush=True)

        total_chunks = (len(tokens) + chunk_size - 1) // chunk_size
        for chunk_idx, start in enumerate(range(0, len(tokens), chunk_size)):
            end = start + chunk_size
            chunk = tokens[start:end]
            chunk_embeddings = all_embeddings[start:end]
            self.graduator.add_tokens_with_embeddings(chunk, chunk_embeddings)

            if chunk_idx % 50 == 0:
                print(f"  Processed {chunk_idx}/{total_chunks} chunks", flush=True)

        # Graph mutations change RT embeddings; ensure retriever rebuilds on first query.
        self.retriever.invalidate_index()
        self.health.sync_with_graph()

    def answer_question(self, question: str, use_graph: bool = True) -> str:
        """
        Answer question using graph memory + vanilla window.

        Args:
            question: Question string
            use_graph: Whether to use graph retrieval

        Returns:
            Answer text
        """
        vanilla_tokens = self.graduator.get_vanilla_window()

        used_graph = False
        graph_tokens: List[str] = []

        if use_graph and self.graph.cluster_count() > 0:
            self.health.sync_with_graph()
            query_embedding = np.array(self.embedder.encode([question])[0])

            # Per-query validation: try activating the most relevant PENDING clusters.
            candidates = self.retriever.rank_clusters(query_embedding, top_k=8)
            for cluster_id, _ in candidates:
                if cluster_id not in self.health.sector_states:
                    self.health.register_sector(cluster_id)

                state = self.health.get_sector_state(cluster_id)
                if state != SectorState.PENDING:
                    continue

                cluster = self.graph.get_cluster(cluster_id)
                if not cluster:
                    continue

                test_queries = self.validator._generate_test_queries(cluster)
                passed, _score = self.validator.validate_sector(cluster_id, test_queries)
                if passed:
                    self.health.set_sector_state(cluster_id, SectorState.ACTIVE)
                else:
                    self.health.set_sector_state(cluster_id, SectorState.FALLBACK)

            active_cluster_ids = set(self.health.get_active_sectors())
            candidate_active = {cid for cid, _ in candidates if cid in active_cluster_ids}
            allowed_cluster_ids = candidate_active if candidate_active else active_cluster_ids

            if allowed_cluster_ids:
                graph_tokens = self.retriever.retrieve_with_traversal(
                    query_embedding,
                    max_tokens=2000,
                    max_hops=2,
                    allowed_cluster_ids=allowed_cluster_ids
                )
                used_graph = len(graph_tokens) > 0

        context_tokens = (graph_tokens + vanilla_tokens) if used_graph else vanilla_tokens
        self.health.record_query(used_graph=used_graph)

        answer = self.backbone.answer_question(question, context_tokens)
        return answer

    def validate_all_sectors(self):
        """Validate all pending sectors."""
        self.health.sync_with_graph()
        pending = self.health.get_pending_sectors()

        for cluster_id in pending:
            cluster = self.graph.get_cluster(cluster_id)
            if not cluster:
                continue

            test_queries = self.validator._generate_test_queries(cluster)
            passed, score = self.validator.validate_sector(cluster_id, test_queries)

            if passed:
                self.health.set_sector_state(cluster_id, SectorState.ACTIVE)
            else:
                self.health.set_sector_state(cluster_id, SectorState.FALLBACK)

    def get_stats(self) -> dict:
        """Get system statistics."""
        return self.health.get_stats()
