"""SQLite persistence for graph memory."""

import sqlite3
import json
import numpy as np
from typing import Optional, List, Tuple
from core.graph import GraphMemory
from core.cluster import Cluster
import config


class GraphDatabase:
    """Handles SQLite persistence for graph memory."""

    def __init__(self, db_path: str = config.DB_PATH):
        """
        Initialize database connection.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self._create_schema()

    def _create_schema(self):
        """Create database schema if not exists."""
        cursor = self.conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS clusters (
                cluster_id TEXT PRIMARY KEY,
                tokens TEXT NOT NULL,
                embeddings BLOB NOT NULL,
                representative_indices TEXT NOT NULL,
                confidence REAL NOT NULL,
                access_count INTEGER NOT NULL,
                creation_time INTEGER NOT NULL
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS edges (
                cluster_id_1 TEXT NOT NULL,
                cluster_id_2 TEXT NOT NULL,
                weight REAL NOT NULL,
                PRIMARY KEY (cluster_id_1, cluster_id_2)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)

        self.conn.commit()

    def save_graph(self, graph: GraphMemory):
        """
        Save entire graph to database.

        Args:
            graph: GraphMemory instance to save
        """
        cursor = self.conn.cursor()

        cursor.execute("DELETE FROM clusters")
        cursor.execute("DELETE FROM edges")

        for cluster_id, cluster in graph.clusters.items():
            tokens_json = json.dumps(cluster.tokens)
            embeddings_bytes = cluster.embeddings.tobytes()
            rep_indices_json = json.dumps(cluster.representative_indices)

            cursor.execute("""
                INSERT INTO clusters VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                cluster_id,
                tokens_json,
                embeddings_bytes,
                rep_indices_json,
                cluster.confidence,
                cluster.access_count,
                cluster.creation_time
            ))

        for edge in graph.graph.edges(data=True):
            cluster_id_1, cluster_id_2, data = edge
            weight = data.get('weight', 1.0)

            cursor.execute("""
                INSERT OR REPLACE INTO edges VALUES (?, ?, ?)
            """, (cluster_id_1, cluster_id_2, weight))

        cursor.execute("""
            INSERT OR REPLACE INTO metadata VALUES (?, ?)
        """, ('next_cluster_id', str(graph.next_cluster_id)))

        if len(graph.clusters) > 0:
            first_cluster = next(iter(graph.clusters.values()))
            embedding_dim = first_cluster.embeddings.shape[1]
            cursor.execute("""
                INSERT OR REPLACE INTO metadata VALUES (?, ?)
            """, ('embedding_dim', str(embedding_dim)))

        self.conn.commit()

    def load_graph(self) -> GraphMemory:
        """
        Load graph from database.

        Returns:
            GraphMemory instance
        """
        cursor = self.conn.cursor()
        graph = GraphMemory()

        cursor.execute("SELECT value FROM metadata WHERE key = ?", ('embedding_dim',))
        dim_result = cursor.fetchone()
        embedding_dim = int(dim_result[0]) if dim_result else 384

        cursor.execute("SELECT * FROM clusters")
        rows = cursor.fetchall()

        for row in rows:
            cluster_id, tokens_json, embeddings_bytes, rep_indices_json, confidence, access_count, creation_time = row

            tokens = json.loads(tokens_json)
            embeddings = np.frombuffer(embeddings_bytes, dtype=np.float32)
            embeddings = embeddings.reshape(-1, embedding_dim)

            cluster = Cluster(cluster_id, tokens, embeddings)
            cluster.representative_indices = json.loads(rep_indices_json)
            cluster.confidence = confidence
            cluster.access_count = access_count
            cluster.creation_time = creation_time

            graph.clusters[cluster_id] = cluster
            graph.graph.add_node(cluster_id, cluster=cluster)

        cursor.execute("SELECT * FROM edges")
        edges = cursor.fetchall()

        for cluster_id_1, cluster_id_2, weight in edges:
            graph.graph.add_edge(cluster_id_1, cluster_id_2, weight=weight)

        cursor.execute("SELECT value FROM metadata WHERE key = ?", ('next_cluster_id',))
        result = cursor.fetchone()
        if result:
            graph.next_cluster_id = int(result[0])

        return graph

    def close(self):
        """Close database connection."""
        self.conn.close()
