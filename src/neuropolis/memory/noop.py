"""Strict zero-memory identity plugin (`OFF` / memoryless null control)."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import uuid
import numpy as np

from neuropolis.core.contracts import EpisodicMemoryRecord
from neuropolis.core.registry import PluginNamespace, register_plugin


@register_plugin(PluginNamespace.MEMORY, "noop")
class NoOpMemoryPlugin:
    """Identity memoryless plugin storing and retrieving zero episodic records."""

    plugin_name: str = "noop"
    plugin_version: str = "3.0.0"

    def __init__(self, **params: Any) -> None:
        self.params: Dict[str, Any] = dict(params)

    def write_episode(
        self,
        owner_id: str,
        tick: int,
        event_type: str,
        summary_text: str,
        salience_score: float = 1.0,
    ) -> EpisodicMemoryRecord:
        return EpisodicMemoryRecord(
            mem_id=f"noop_{tick:04d}_{uuid.uuid4().hex[:6]}",
            agent_id=owner_id,
            tick=tick,
            event_type=event_type,  # type: ignore[arg-type]
            summary_text=summary_text[:110],
            salience_score=max(0.0, float(salience_score)),
        )

    def retrieve(
        self,
        owner_id: str,
        query_text: str,
        current_tick: int,
        stress_index: float,
        rng: np.random.Generator,
    ) -> Dict[str, Any]:
        return {
            "agent_id": owner_id,
            "records": [],
            "top_k_used": 0,
            "noise_sigma_used": 0.0,
            "friction_enabled": False,
            "total_candidate_pool": 0,
        }

    def update_peer_reliability(
        self, owner_id: str, peer_id: str, completed_signal: float, tick: int
    ) -> float:
        return 0.5

    def get_top_peers_summary(
        self, owner_id: str, max_peers: int = 3
    ) -> List[Tuple[str, float, int]]:
        return []

    def clone_for_shadow_branch(self) -> NoOpMemoryPlugin:
        return NoOpMemoryPlugin(**self.params)

    def close(self) -> None:
        return None

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "mode": "identity_noop",
        }
