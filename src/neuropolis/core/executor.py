"""
Hardware-Aware Wave Partitioner (`WaveExecutor`).

Closes `BUG-08` (Tick-1 single-wave cold-start deadlock):
  - `TWO_SUBWAVE_GPU_BATCH` (default on both RTX 3050 & Kaggle Dual-T4): partitions
    shuffled living agents into 2 balanced GPU micro-waves (`[N//2, N - N//2]`, capped
    at `max_batch_size=12`). Wave 1 posts & settles orders onto the CDA order book and
    refreshes the L2 snapshot BEFORE Wave 2 deliberates—preserving GPU batching speedup
    while enabling immediate Tick-1 intra-tick crossing.
  - `SEQUENTIAL`: waves of size `1` (each agent sees the immediately updated book).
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
        max_batch_size: int = 12,
    ) -> List[List[str]]:
        agents = list(living_agent_ids)
        n = len(agents)
        if n == 0:
            return []

        if strategy == ExecutionStrategy.SEQUENTIAL or n == 1:
            return [[aid] for aid in agents]

        cap = max(1, int(max_batch_size))
        if strategy == ExecutionStrategy.TWO_SUBWAVE_GPU_BATCH:
            # Strictly at least 2 waves when n >= 2 so Wave 2 observes Wave 1's CDA quotes
            first_cut = max(1, n // 2)
            first_half = agents[:first_cut]
            second_half = agents[first_cut:]
            waves: List[List[str]] = []
            for half in (first_half, second_half):
                for start in range(0, len(half), cap):
                    waves.append(half[start : start + cap])
            return waves

        # DISTRIBUTED_RAY / multi-chunk batching
        num_waves = max(2 if n >= 2 else 1, int(math.ceil(n / float(cap))))
        chunk = max(1, int(math.ceil(n / float(num_waves))))
        return [agents[i : i + chunk] for i in range(0, n, chunk)]
