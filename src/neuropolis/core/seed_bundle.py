"""
Deterministic 6-stream Common Random Numbers (CRN) `SeedBundle`.

Prevents cross-subsystem RNG contamination across population synthesis, arrival order,
episodic memory noise, steering controls, policy sampling, and statistical evaluation.
Also provides batch-size-invariant per-(tick, agent, stage, retry) torch sub-seeds
closing the CRN batching defect (`NEW-07`).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
from typing import Dict
import numpy as np

STREAM_NAMES = (
    "population",
    "arrival_order",
    "memory_noise",
    "steering",
    "policy",
    "evaluation",
)


def derive_uint32_seed(*parts: object) -> int:
    """Deterministically hashes arbitrary key parts into a 31-bit non-negative integer seed."""
    joined = "::".join(str(p) for p in parts)
    digest = hashlib.sha256(joined.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) & 0x7FFFFFFF


@dataclass
class SeedBundle:
    """Isolated deterministic RNG streams bound to a single `(master_seed, economy_seed)`."""

    master_seed: int
    economy_seed: int
    streams: Dict[str, np.random.Generator]

    @classmethod
    def from_economy_seed(cls, master_seed: int, economy_seed: int) -> SeedBundle:
        streams: Dict[str, np.random.Generator] = {}
        for stream_name in STREAM_NAMES:
            sub_seed = derive_uint32_seed(
                "neuropolis_v3", master_seed, economy_seed, stream_name
            )
            streams[stream_name] = np.random.default_rng(sub_seed)
        return cls(
            master_seed=int(master_seed),
            economy_seed=int(economy_seed),
            streams=streams,
        )

    @property
    def population(self) -> np.random.Generator:
        return self.streams["population"]

    @property
    def arrival_order(self) -> np.random.Generator:
        return self.streams["arrival_order"]

    @property
    def memory_noise(self) -> np.random.Generator:
        return self.streams["memory_noise"]

    @property
    def steering(self) -> np.random.Generator:
        return self.streams["steering"]

    @property
    def policy(self) -> np.random.Generator:
        return self.streams["policy"]

    @property
    def evaluation(self) -> np.random.Generator:
        return self.streams["evaluation"]

    def derive_turn_subseed(
        self,
        tick: int,
        agent_id: str,
        stage: str,
        retry_idx: int = 0,
    ) -> int:
        """
        Batch-size-invariant deterministic sub-seed strictly keyed on
        `(economy_seed, tick, agent_id, stage, retry_idx)`.
        """
        return derive_uint32_seed(
            "turn", self.economy_seed, tick, agent_id, stage, retry_idx
        )

    def clone(self) -> SeedBundle:
        """Exact bit-state clone for Common Random Numbers windfall shadow branches."""
        cloned_streams: Dict[str, np.random.Generator] = {}
        for name, gen in self.streams.items():
            cloned_streams[name] = copy.deepcopy(gen)
        return SeedBundle(
            master_seed=self.master_seed,
            economy_seed=self.economy_seed,
            streams=cloned_streams,
        )
