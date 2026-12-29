"""
Factor B: Domain-General Episodic Memory Friction & Scoped TMS Plugin (`episodic_friction`).

Fixes:
  - `NEW-04`: Strictly honors `config.stress_activation_threshold` so Top-K contraction
    and retrieval noise engage cleanly only when `stress_index > stress_activation_threshold`.
  - `NEW-05`: Automatically hydrates per-agent vectorized NumPy cache from persistent
    `IMemoryStorage` on disk reload, and cleanly isolates + closes shadow-branch clones.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import uuid
import numpy as np

from neuropolis.core.contracts import EpisodicMemoryRecord, MemoryFrictionConfig
from neuropolis.core.protocols import IMemorySelectorPolicy, IMemoryStorage
from neuropolis.core.registry import PluginNamespace, register_plugin
from neuropolis.memory.embedders import DeterministicHashEmbedder
from neuropolis.memory.selector_policy import RecencySalienceMemorySelector
from neuropolis.memory.storage_sqlite_wal import SQLiteWALMemoryStorage


class EpistemicIsolationError(PermissionError):
    """Raised whenever an agent attempts to read or mutate another agent's private memory."""


class ScopedMemoryHandle:
    """Enforces strict epistemic isolation locking all reads/writes to `owner_id`."""

    def __init__(self, store: EpisodicMemoryFrictionPlugin, owner_id: str) -> None:
        self._store = store
        self.owner_id = owner_id

    def _assert_owner(self, requested_agent_id: str) -> None:
        if requested_agent_id != self.owner_id:
            raise EpistemicIsolationError(
                f"Epistemic Isolation Violation: Handle '{self.owner_id}' "
                f"cannot access '{requested_agent_id}'."
            )

    def write_episode(
        self,
        agent_id: str,
        tick: int,
        event_type: str,
        summary_text: str,
        salience_score: float = 1.0,
    ) -> EpisodicMemoryRecord:
        self._assert_owner(agent_id)
        return self._store.write_episode(
            owner_id=self.owner_id,
            tick=tick,
            event_type=event_type,
            summary_text=summary_text,
            salience_score=salience_score,
        )

    def retrieve(
        self,
        agent_id: str,
        query_text: str,
        current_tick: int,
        stress_index: float,
        rng: np.random.Generator,
    ) -> Dict[str, Any]:
        self._assert_owner(agent_id)
        return self._store.retrieve(
            owner_id=self.owner_id,
            query_text=query_text,
            current_tick=current_tick,
            stress_index=stress_index,
            rng=rng,
        )

    def update_peer_reliability(
        self, agent_id: str, peer_id: str, completed_signal: float, tick: int
    ) -> float:
        self._assert_owner(agent_id)
        return self._store.update_peer_reliability(
            owner_id=self.owner_id,
            peer_id=peer_id,
            completed_signal=completed_signal,
            tick=tick,
        )

    def get_top_peers_summary(
        self, agent_id: str, max_peers: int = 3
    ) -> List[Tuple[str, float, int]]:
        self._assert_owner(agent_id)
        return self._store.get_top_peers_summary(
            owner_id=self.owner_id, max_peers=max_peers
        )


@register_plugin(PluginNamespace.MEMORY, "episodic_friction")
class EpisodicMemoryFrictionPlugin:
    """Vectorized NumPy RAG + SQLite WAL episodic memory plugin implementing `IMemoryPlugin`."""

    plugin_name: str = "episodic_friction"
    plugin_version: str = "3.0.0"

    def __init__(
        self,
        config: Optional[MemoryFrictionConfig] = None,
        *,
        storage: Optional[IMemoryStorage] = None,
        selector_policy: Optional[IMemorySelectorPolicy] = None,
        token_budget_chars: int = 800,
        **params: Any,
    ) -> None:
        self.config: MemoryFrictionConfig = (
            config if config is not None else MemoryFrictionConfig(**params)
        )
        self.embedder = DeterministicHashEmbedder(
            embedding_dim=self.config.embedding_dim,
            model_name=self.config.embedding_model_name,
            use_neural_backend=self.config.use_neural_embeddings,
        )
        self.storage: IMemoryStorage = (
            storage
            if storage is not None
            else SQLiteWALMemoryStorage(
                db_path=self.config.db_path,
                embedding_dim=self.config.embedding_dim,
            )
        )
        self.selector_policy: IMemorySelectorPolicy = (
            selector_policy
            if selector_policy is not None
            else RecencySalienceMemorySelector()
        )
        self.token_budget_chars: int = max(64, int(token_budget_chars))
        self._mem_cache: Dict[str, List[Tuple[EpisodicMemoryRecord, np.ndarray]]] = {}

    def get_scoped_handle(self, owner_id: str) -> ScopedMemoryHandle:
        return ScopedMemoryHandle(self, owner_id)

    def compute_effective_top_k_and_sigma(self, stress_index: float) -> Tuple[int, float]:
        """
        Computes stress-modulated `(top_k, noise_sigma)` strictly honoring
        `config.stress_activation_threshold` (`NEW-04` closure).
        """
        s = max(0.0, min(1.0, float(stress_index)))
        k_max = int(self.config.top_k_calm)
        k_min = min(k_max, int(self.config.top_k_stressed))

        if not self.config.enabled:
            return (k_max, 0.0)

        thresh = max(0.0, min(0.999, float(self.config.stress_activation_threshold)))
        if s <= thresh:
            return (k_max, 0.0)

        s_eff = max(0.0, min(1.0, (s - thresh) / max(1e-6, 1.0 - thresh)))
        eff_k = max(k_min, int(math.floor(k_max - (k_max - k_min) * s_eff)))
        eff_sigma = round(float(self.config.similarity_noise_sigma_max) * s_eff, 6)
        return (eff_k, eff_sigma)

    def _hydrate_if_needed(
        self, owner_id: str, current_tick: int
    ) -> List[Tuple[EpisodicMemoryRecord, np.ndarray]]:
        min_keep_tick = max(0, int(current_tick) - int(self.config.max_retention_ticks))
        if owner_id not in self._mem_cache:
            loaded = self.storage.load_agent_episodes(
                agent_id=owner_id,
                min_tick=min_keep_tick,
                limit=int(self.config.max_episodic_capacity),
            )
            self._mem_cache[owner_id] = loaded
        bucket = self._mem_cache[owner_id]
        if bucket and bucket[0][0].tick < min_keep_tick:
            bucket = [(r, e) for r, e in bucket if r.tick >= min_keep_tick]
            self._mem_cache[owner_id] = bucket
        return bucket

    def write_episode(
        self,
        owner_id: str,
        tick: int,
        event_type: str,
        summary_text: str,
        salience_score: float = 1.0,
        *,
        artifact_id: Optional[str] = None,
        parent_artifact_ids: Optional[List[str]] = None,
    ) -> EpisodicMemoryRecord:
        safe_summary = summary_text.strip()[: int(self.config.max_summary_chars)]
        emb = self.embedder.embed(safe_summary)
        mem_id = f"ep_{tick:04d}_{uuid.uuid4().hex[:8]}"
        record = EpisodicMemoryRecord(
            mem_id=mem_id,
            agent_id=owner_id,
            tick=int(tick),
            event_type=event_type,  # type: ignore[arg-type]
            summary_text=safe_summary,
            salience_score=max(0.05, float(salience_score)),
            embedding=None,
            artifact_id=artifact_id or mem_id,
            parent_artifact_ids=list(parent_artifact_ids or []),
        )

        cap = int(self.config.max_episodic_capacity)
        min_keep_tick = max(0, int(tick) - int(self.config.max_retention_ticks))
        bucket = self._hydrate_if_needed(owner_id, tick)
        bucket.append((record, emb))
        if len(bucket) > cap or (bucket and bucket[0][0].tick < min_keep_tick):
            self._mem_cache[owner_id] = [
                (r, e) for r, e in bucket if r.tick >= min_keep_tick
            ][-cap:]

        self.storage.insert_episode(record, emb)
        return record

    def retrieve(
        self,
        owner_id: str,
        query_text: str,
        current_tick: int,
        stress_index: float,
        rng: np.random.Generator,
    ) -> Dict[str, Any]:
        eff_k, eff_sigma = self.compute_effective_top_k_and_sigma(stress_index)
        entries = self._hydrate_if_needed(owner_id, current_tick)
        if not entries:
            return {
                "agent_id": owner_id,
                "records": [],
                "top_k_used": eff_k,
                "noise_sigma_used": eff_sigma,
                "friction_enabled": self.config.enabled,
                "total_candidate_pool": 0,
            }

        q_vec = self.embedder.embed(query_text)
        if self.config.enabled and eff_sigma > 1e-8:
            emb_noise = rng.normal(
                0.0,
                eff_sigma / math.sqrt(float(self.config.embedding_dim)),
                size=q_vec.shape,
            ).astype(np.float32)
            q_noisy = q_vec + emb_noise
            q_norm = float(np.linalg.norm(q_noisy))
            if q_norm > 1e-8:
                q_vec = q_noisy / q_norm

        e_mat = np.stack([e for _, e in entries], axis=0)
        cos_sims = e_mat @ q_vec
        ticks_arr = np.asarray([r.tick for r, _ in entries], dtype=np.float32)
        sals_arr = np.asarray([r.salience_score for r, _ in entries], dtype=np.float32)
        delta_t = np.maximum(0.0, float(current_tick) - ticks_arr)
        sal_recency = sals_arr * np.exp(-0.15 * delta_t)

        w_sal = float(self.config.recency_salience_weight)
        eff_w_sal = (
            min(0.75, w_sal + 0.35 * max(0.0, min(1.0, float(stress_index))))
            if (self.config.enabled and eff_sigma > 0.0)
            else w_sal
        )
        scores = (1.0 - eff_w_sal) * cos_sims + eff_w_sal * sal_recency
        if self.config.enabled and eff_sigma > 1e-8:
            scores = scores + rng.normal(0.0, eff_sigma, size=scores.shape)

        selected, weights_mu = self.selector_policy.select_memories(
            [r for r, _ in entries],
            [float(s) for s in scores.tolist()],
            top_k=eff_k,
            token_budget_chars=self.token_budget_chars,
        )

        return {
            "agent_id": owner_id,
            "records": selected,
            "selection_weights_mu": weights_mu,
            "top_k_used": eff_k,
            "noise_sigma_used": eff_sigma,
            "friction_enabled": self.config.enabled,
            "total_candidate_pool": len(entries),
        }

    def update_peer_reliability(
        self, owner_id: str, peer_id: str, completed_signal: float, tick: int
    ) -> float:
        return self.storage.update_peer_reliability(
            owner_id=owner_id,
            peer_id=peer_id,
            completed_signal=completed_signal,
            tick=tick,
        )

    def get_top_peers_summary(
        self, owner_id: str, max_peers: int = 3
    ) -> List[Tuple[str, float, int]]:
        return self.storage.get_top_peers_summary(
            owner_id=owner_id, max_peers=max_peers
        )

    def clone_for_shadow_branch(self) -> EpisodicMemoryFrictionPlugin:
        cloned = EpisodicMemoryFrictionPlugin(
            config=self.config.model_copy(deep=True),
            storage=self.storage.clone_isolated(),
        )
        cloned.embedder = self.embedder
        cloned._mem_cache = {
            aid: [(rec.model_copy(), emb.copy()) for rec, emb in entries]
            for aid, entries in self._mem_cache.items()
        }
        return cloned

    def close(self) -> None:
        self.storage.close()

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "enabled": self.config.enabled,
            "stress_activation_threshold": self.config.stress_activation_threshold,
            "top_k_calm": self.config.top_k_calm,
            "top_k_stressed": self.config.top_k_stressed,
            "storage": self.storage.describe(),
        }
