"""
Token-Budgeted Episodic Memory Selector Policy (`IMemorySelectorPolicy`).

Selects episodic memories with normalized attention/salience weights `mu_i^t`
subject to both Top-K cardinality and character/token budget `sum l(m) <= token_budget_chars`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

from neuropolis.core.contracts import EpisodicMemoryRecord


class RecencySalienceMemorySelector:
    """Default greedy budget-respecting memory selector implementing `IMemorySelectorPolicy`."""

    plugin_name: str = "recency_salience_selector"
    plugin_version: str = "3.2.0"

    def __init__(self, temperature: float = 0.5) -> None:
        self.temperature: float = max(1e-4, float(temperature))

    def select_memories(
        self,
        records: Sequence[EpisodicMemoryRecord],
        scores: Sequence[float],
        *,
        top_k: int,
        token_budget_chars: int,
    ) -> Tuple[List[EpisodicMemoryRecord], List[float]]:
        if not records or top_k <= 0 or token_budget_chars <= 0:
            return ([], [])

        ranked = sorted(
            zip(records, scores, strict=True),
            key=lambda pair: float(pair[1]),
            reverse=True,
        )

        chosen_recs: List[EpisodicMemoryRecord] = []
        chosen_scores: List[float] = []
        used_chars = 0

        for rec, sc in ranked:
            if len(chosen_recs) >= int(top_k):
                break
            cost = len(rec.summary_text)
            if chosen_recs and (used_chars + cost) > int(token_budget_chars):
                continue
            chosen_recs.append(rec)
            chosen_scores.append(float(sc))
            used_chars += cost

        if not chosen_scores:
            return ([], [])

        max_s = max(chosen_scores)
        exps = [math.exp((s - max_s) / self.temperature) for s in chosen_scores]
        denom = max(1e-12, sum(exps))
        weights_mu = [round(e / denom, 6) for e in exps]
        return (chosen_recs, weights_mu)

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "temperature": self.temperature,
        }
