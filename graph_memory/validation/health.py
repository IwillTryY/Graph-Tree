"""Health monitoring for graph memory system."""

from enum import Enum
from typing import Dict, List
from core.graph import GraphMemory
import config


class SectorState(str, Enum):
    """Tracks state of a graph sector."""

    PENDING = "pending"
    ACTIVE = "active"
    FALLBACK = "fallback"


class HealthMonitor:
    """Tracks graph coverage ratio and sector states."""

    def __init__(self, graph: GraphMemory):
        """
        Initialize health monitor.

        Args:
            graph: GraphMemory instance
        """
        self.graph = graph
        self.sector_states: Dict[str, SectorState] = {}
        self.total_queries = 0
        self.graph_served_queries = 0

    def register_sector(self, cluster_id: str):
        """Register a graph cluster in sector_states as PENDING."""
        if self.graph.get_cluster(cluster_id) is None:
            raise KeyError(f"Cannot register unknown cluster_id: {cluster_id}")

        self.sector_states.setdefault(cluster_id, SectorState.PENDING)

    def sync_with_graph(self, prune: bool = True):
        """
        Register any missing clusters as PENDING.

        Args:
            prune: Drop states for clusters that no longer exist (e.g., after splits)
        """
        cluster_ids = set(self.graph.get_all_cluster_ids())
        for cluster_id in cluster_ids:
            self.sector_states.setdefault(cluster_id, SectorState.PENDING)

        if prune:
            stale = [cid for cid in self.sector_states.keys() if cid not in cluster_ids]
            for cid in stale:
                del self.sector_states[cid]

    def set_sector_state(self, cluster_id: str, state: SectorState):
        """
        Set sector state.

        Args:
            cluster_id: Cluster ID
            state: One of SectorState constants
        """
        if not isinstance(state, SectorState):
            raise TypeError(f"state must be SectorState, got {type(state).__name__}")

        if cluster_id not in self.sector_states:
            raise KeyError(
                f"Cannot set state for unregistered cluster_id: {cluster_id}. "
                f"Call register_sector() / sync_with_graph() first."
            )

        if self.graph.get_cluster(cluster_id) is None:
            raise KeyError(f"Cannot set state for cluster_id not in graph: {cluster_id}")

        current = self.sector_states[cluster_id]
        if current == state:
            return

        allowed_transitions = {
            SectorState.PENDING: {SectorState.ACTIVE, SectorState.FALLBACK},
            SectorState.ACTIVE: {SectorState.FALLBACK},
            SectorState.FALLBACK: set(),
        }

        if state not in allowed_transitions[current]:
            raise ValueError(f"Illegal sector transition {current.value} -> {state.value} for {cluster_id}")

        self.sector_states[cluster_id] = state

    def get_sector_state(self, cluster_id: str) -> SectorState:
        """Get sector state (requires cluster to be registered)."""
        if cluster_id not in self.sector_states:
            raise KeyError(
                f"Cluster {cluster_id} was never registered. "
                f"Call register_sector() / sync_with_graph() first."
            )
        return self.sector_states[cluster_id]

    def record_query(self, used_graph: bool):
        """
        Record query and whether graph was used.

        Args:
            used_graph: True if graph retrieval was used
        """
        self.total_queries += 1
        if used_graph:
            self.graph_served_queries += 1

    def get_coverage_ratio(self) -> float:
        """Get ratio of queries served by graph vs vanilla fallback."""
        if self.total_queries == 0:
            return 0.0
        return self.graph_served_queries / self.total_queries

    def is_coverage_healthy(self) -> bool:
        """Check if coverage ratio is above warning threshold."""
        return self.get_coverage_ratio() >= config.GRAPH_COVERAGE_WARNING

    def get_active_sectors(self) -> List[str]:
        """Get list of active sector IDs."""
        self.sync_with_graph()
        return [cid for cid, state in self.sector_states.items() if state == SectorState.ACTIVE]

    def get_pending_sectors(self) -> List[str]:
        """Get list of pending sector IDs."""
        self.sync_with_graph()
        return [cid for cid, state in self.sector_states.items() if state == SectorState.PENDING]

    def get_stats(self) -> Dict:
        """Get health statistics."""
        return {
            "total_queries": self.total_queries,
            "graph_served": self.graph_served_queries,
            "coverage_ratio": self.get_coverage_ratio(),
            "active_sectors": len(self.get_active_sectors()),
            "pending_sectors": len(self.get_pending_sectors()),
            "total_clusters": self.graph.cluster_count()
        }
