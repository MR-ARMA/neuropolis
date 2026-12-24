"""
Hardware-Aware Wave Partitioner (`WaveExecutor`).

Strategies:
  - `ADAPTIVE_SUBWAVE_GPU_BATCH` (~2x T4 throughput): splits into 2 balanced subwaves
    on `tick <= 1` (seeding the empty CDA order book immediately for intra-tick crossing)
    and executes 1 fused GPU batch (up to `max_batch_size=12`) on `tick >= 2` once
    resting orders are already on the book (`TTL = 3`).
  - `TWO_SUBWAVE_GPU_BATCH`: always partitions into 2 balanced subwaves per tick.
  - `SEQUENTIAL`: waves of size `1`.
  - `DISTRIBUTED_RAY`: balanced waves up to `max_batch_size` across worker shards.
"""

from __future__ import annotations

import math
from typing import List, Sequence

from neuropolis.core.contracts import ExecutionStrategy


class WaveExecutor:
    """Partitions shuffled living agents into deterministic execution micro-waves."""

    @staticmethod
    def partition_waves(
        living_agent_ids: Sequence[str],
        strategy: ExecutionStrategy,
        *,
        tick: int = 1,
        max_batch_size: int = 12,
    ) -> List[List[str]]:
        agents = list(living_agent_ids)
        n = len(agents)
        if n == 0:
            return []

        if strategy == ExecutionStrategy.SEQUENTIAL or n == 1:
            return [[aid] for aid in agents]

        cap = max(1, int(max_batch_size))

        if strategy == ExecutionStrategy.ADAPTIVE_SUBWAVE_GPU_BATCH:
            if int(tick) <= 1:
                first_cut = max(1, n // 2)
                waves: List[List[str]] = []
                for half in (agents[:first_cut], agents[first_cut:]):
                    for start in range(0, len(half), cap):
                        waves.append(half[start : start + cap])
                return waves
            return [agents[i : i + cap] for i in range(0, n, cap)]

        if strategy == ExecutionStrategy.TWO_SUBWAVE_GPU_BATCH:
            first_cut = max(1, n // 2)
            waves = []
            for half in (agents[:first_cut], agents[first_cut:]):
                for start in range(0, len(half), cap):
                    waves.append(half[start : start + cap])
            return waves

        num_waves = max(2 if n >= 2 else 1, int(math.ceil(n / float(cap))))
        chunk = max(1, int(math.ceil(n / float(num_waves))))
        return [agents[i : i + chunk] for i in range(0, n, chunk)]
