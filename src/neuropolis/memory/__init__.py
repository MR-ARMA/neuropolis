"""Epistemically isolated episodic memory, friction RAG, and storage adapters."""

from __future__ import annotations

from neuropolis.memory.embedders import DeterministicHashEmbedder
from neuropolis.memory.episodic_friction import (
    EpistemicIsolationError,
    EpisodicMemoryFrictionPlugin,
    ScopedMemoryHandle,
)
from neuropolis.memory.noop import NoOpMemoryPlugin
from neuropolis.memory.selector_policy import RecencySalienceMemorySelector
from neuropolis.memory.storage_sqlite_wal import SQLiteWALMemoryStorage

__all__ = [
    "DeterministicHashEmbedder",
    "EpistemicIsolationError",
    "EpisodicMemoryFrictionPlugin",
    "NoOpMemoryPlugin",
    "RecencySalienceMemorySelector",
    "SQLiteWALMemoryStorage",
    "ScopedMemoryHandle",
]
