"""
Scoped SQLite WAL Memory Storage Adapter (`storage_sqlite_wal`).

Closes `NEW-05`:
  - Stores compact float32 `embedding_blob` directly in SQLite so reloading an on-disk
    database hydrates the exact vectorized memory cache losslessly on resume.
  - Provides leak-free `close()` and isolated `iterdump()` cloning (`clone_isolated`)
    for paired exogenous-windfall shadow branches.
"""

from __future__ import annotations

import sqlite3
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from neuropolis.core.contracts import EpisodicMemoryRecord
from neuropolis.core.registry import PluginNamespace, register_plugin


@register_plugin(PluginNamespace.MEMORY_STORAGE, "storage_sqlite_wal")
class SQLiteWALMemoryStorage:
    """SQLite WAL storage backend implementing `IMemoryStorage`."""

    plugin_name: str = "storage_sqlite_wal"
    plugin_version: str = "3.0.0"

    def __init__(self, db_path: str = ":memory:", embedding_dim: int = 384) -> None:
        self.db_path: str = str(db_path)
        self.embedding_dim: int = int(embedding_dim)
        self._closed: bool = False
        self._shared_conn: Optional[sqlite3.Connection] = (
            sqlite3.connect(":memory:") if self.db_path == ":memory:" else None
        )
        if self._shared_conn is not None:
            self._shared_conn.row_factory = sqlite3.Row
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("Cannot access closed SQLiteWALMemoryStorage.")
        if self._shared_conn is not None:
            return self._shared_conn
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _close_if_transient(self, conn: sqlite3.Connection) -> None:
        if self._shared_conn is None:
            conn.close()

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS episodic_memory (
                    mem_id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL,
                    tick INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    summary_text TEXT NOT NULL,
                    salience_score REAL NOT NULL,
                    embedding_blob BLOB NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_ep_agent_tick
                    ON episodic_memory (agent_id, tick DESC);

                CREATE TABLE IF NOT EXISTS tms_peer_directory (
                    owner_id TEXT NOT NULL,
                    peer_id TEXT NOT NULL,
                    alpha_obs REAL NOT NULL DEFAULT 2.0,
                    beta_obs REAL NOT NULL DEFAULT 2.0,
                    interaction_count INTEGER NOT NULL DEFAULT 0,
                    last_tick INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (owner_id, peer_id)
                );
                """
            )
            conn.commit()
        finally:
            self._close_if_transient(conn)

    def insert_episode(
        self, record: EpisodicMemoryRecord, embedding: np.ndarray
    ) -> None:
        blob = np.asarray(embedding, dtype=np.float32).tobytes()
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO episodic_memory (
                    mem_id, agent_id, tick, event_type, summary_text, salience_score, embedding_blob
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    record.mem_id,
                    record.agent_id,
                    record.tick,
                    record.event_type,
                    record.summary_text,
                    record.salience_score,
                    sqlite3.Binary(blob),
                ),
            )
            conn.commit()
        finally:
            self._close_if_transient(conn)

    def load_agent_episodes(
        self, agent_id: str, min_tick: int, limit: int
    ) -> List[Tuple[EpisodicMemoryRecord, np.ndarray]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT mem_id, agent_id, tick, event_type, summary_text, salience_score, embedding_blob
                FROM episodic_memory
                WHERE agent_id = ? AND tick >= ?
                ORDER BY tick DESC
                LIMIT ?;
                """,
                (agent_id, int(min_tick), max(1, int(limit))),
            ).fetchall()
        finally:
            self._close_if_transient(conn)

        entries: List[Tuple[EpisodicMemoryRecord, np.ndarray]] = []
        for row in reversed(rows):
            rec = EpisodicMemoryRecord(
                mem_id=str(row["mem_id"]),
                agent_id=str(row["agent_id"]),
                tick=int(row["tick"]),
                event_type=row["event_type"],
                summary_text=str(row["summary_text"]),
                salience_score=float(row["salience_score"]),
                embedding=None,
            )
            raw_blob = bytes(row["embedding_blob"])
            emb = np.frombuffer(raw_blob, dtype=np.float32).copy()
            if emb.size != self.embedding_dim:
                emb = np.zeros((self.embedding_dim,), dtype=np.float32)
            entries.append((rec, emb))
        return entries

    def update_peer_reliability(
        self, owner_id: str, peer_id: str, completed_signal: float, tick: int
    ) -> float:
        sig = max(0.0, min(1.0, float(completed_signal)))
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT alpha_obs, beta_obs, interaction_count
                FROM tms_peer_directory
                WHERE owner_id = ? AND peer_id = ?;
                """,
                (owner_id, peer_id),
            ).fetchone()
            if row is None:
                new_a = 2.0 + sig
                new_b = 2.0 + (1.0 - sig)
                new_n = 1
            else:
                new_a = round(float(row["alpha_obs"]) + sig, 4)
                new_b = round(float(row["beta_obs"]) + (1.0 - sig), 4)
                new_n = int(row["interaction_count"]) + 1

            conn.execute(
                """
                INSERT OR REPLACE INTO tms_peer_directory
                (owner_id, peer_id, alpha_obs, beta_obs, interaction_count, last_tick)
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (owner_id, peer_id, new_a, new_b, new_n, int(tick)),
            )
            conn.commit()
        finally:
            self._close_if_transient(conn)
        return round(new_a / max(1e-6, new_a + new_b), 4)

    def get_top_peers_summary(
        self, owner_id: str, max_peers: int = 3
    ) -> List[Tuple[str, float, int]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT peer_id, alpha_obs, beta_obs, interaction_count
                FROM tms_peer_directory
                WHERE owner_id = ?
                ORDER BY interaction_count DESC, last_tick DESC
                LIMIT ?;
                """,
                (owner_id, max(1, int(max_peers))),
            ).fetchall()
        finally:
            self._close_if_transient(conn)

        return [
            (
                str(r["peer_id"]),
                round(float(r["alpha_obs"]) / max(1e-6, float(r["alpha_obs"]) + float(r["beta_obs"])), 3),
                int(r["interaction_count"]),
            )
            for r in rows
        ]

    def clone_isolated(self) -> SQLiteWALMemoryStorage:
        """Creates an isolated `:memory:` snapshot via `iterdump()` for windfall shadow forks."""
        src_conn = self._connect()
        try:
            src_conn.commit()
            dump_sql = "\n".join(src_conn.iterdump())
        finally:
            self._close_if_transient(src_conn)

        cloned = SQLiteWALMemoryStorage.__new__(SQLiteWALMemoryStorage)
        cloned.db_path = ":memory:"
        cloned.embedding_dim = self.embedding_dim
        cloned._closed = False
        new_conn = sqlite3.connect(":memory:")
        new_conn.row_factory = sqlite3.Row
        new_conn.executescript(dump_sql)
        new_conn.commit()
        cloned._shared_conn = new_conn
        return cloned

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._shared_conn is not None:
                try:
                    self._shared_conn.close()
                finally:
                    self._shared_conn = None

    def __del__(self) -> None:
        self.close()

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "db_path": self.db_path,
            "embedding_dim": self.embedding_dim,
        }
