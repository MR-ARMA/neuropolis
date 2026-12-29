"""
Non-Stationary & Adversarial Bandits (`SlidingWindowUCBController` & `Exp3Controller`).

Designed for drifting multi-agent / shock-regime environments:
  - `SlidingWindowUCBController` (`SW-UCB`, Garivier & Moulines 2011 [VERIFY]).
  - `Exp3Controller` (Auer et al. 2002 [VERIFY]) with importance-weighted unbiased updates.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Any, Deque, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np

from neuropolis.core.contracts import OuterIntervention
from neuropolis.outer_rl.stationary_bandits import build_default_intervention_arms


class SlidingWindowUCBController:
    """Sliding-Window UCB (`SW-UCB`) adapting smoothly to regime shifts & macro shocks."""

    plugin_name: str = "sw_ucb"
    plugin_version: str = "3.2.0"

    def __init__(
        self,
        arms: Optional[Sequence[OuterIntervention]] = None,
        *,
        candidate_gammas: Sequence[float] = (0.0, 4.0, 6.0, 8.0, 12.0),
        vector_key: Literal[
            "appraisal", "action_reject", "action_reject_orth", "placebo", "adjacent", "noop"
        ] = "action_reject",
        window_size: int = 250,
        exploration_c: float = 0.80,
        cost_weight: float = 0.15,
    ) -> None:
        self.arms: List[OuterIntervention] = (
            list(arms)
            if arms is not None
            else build_default_intervention_arms(candidate_gammas, vector_key=vector_key)
        )
        self.window_size: int = max(20, int(window_size))
        self.exploration_c: float = float(exploration_c)
        self.cost_weight: float = float(cost_weight)
        self.reset()

    def reset(self) -> None:
        self.history: Deque[Tuple[int, float]] = deque(maxlen=self.window_size)
        self.total_steps: int = 0

    def select_intervention(
        self, context: Sequence[float], rng: np.random.Generator
    ) -> OuterIntervention:
        self.total_steps += 1
        k = len(self.arms)
        win_counts = np.zeros((k,), dtype=np.int64)
        win_sums = np.zeros((k,), dtype=np.float64)
        for a_idx, val in self.history:
            win_counts[a_idx] += 1
            win_sums[a_idx] += val

        for idx in range(k):
            if win_counts[idx] == 0:
                return self.arms[idx]

        eff_t = max(2, len(self.history))
        means = win_sums / win_counts.astype(np.float64)
        bonuses = self.exploration_c * np.sqrt(
            (2.0 * math.log(eff_t)) / win_counts.astype(np.float64)
        )
        best_idx = int(np.argmax(means + bonuses))
        return self.arms[best_idx]

    def update(
        self,
        context: Sequence[float],
        intervention: OuterIntervention,
        reward: float,
        cost: float,
        *,
        lyapunov_drift: float = 0.0,
    ) -> Dict[str, float]:
        net_u = float(reward) - self.cost_weight * float(cost)
        self.history.append((int(intervention.arm_index), net_u))
        return {"dual_multiplier_nu": 0.0}

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "window_size": self.window_size,
            "num_arms": len(self.arms),
        }


class Exp3Controller:
    """Adversarial Exp3 controller for non-stationary multi-agent strategic feedback."""

    plugin_name: str = "exp3"
    plugin_version: str = "3.2.0"

    def __init__(
        self,
        arms: Optional[Sequence[OuterIntervention]] = None,
        *,
        candidate_gammas: Sequence[float] = (0.0, 4.0, 6.0, 8.0, 12.0),
        vector_key: Literal[
            "appraisal", "action_reject", "action_reject_orth", "placebo", "adjacent", "noop"
        ] = "action_reject",
        gamma_explore: float = 0.08,
        cost_weight: float = 0.15,
    ) -> None:
        self.arms: List[OuterIntervention] = (
            list(arms)
            if arms is not None
            else build_default_intervention_arms(candidate_gammas, vector_key=vector_key)
        )
        self.gamma_explore: float = max(0.01, min(0.50, float(gamma_explore)))
        self.cost_weight: float = float(cost_weight)
        self.reset()

    def reset(self) -> None:
        k = len(self.arms)
        self.log_weights = np.zeros((k,), dtype=np.float64)
        self._last_probs = np.full((k,), 1.0 / float(max(1, k)), dtype=np.float64)

    def _compute_probs(self) -> np.ndarray:
        k = len(self.arms)
        shifted = self.log_weights - float(np.max(self.log_weights))
        w = np.exp(shifted)
        w_sum = max(1e-12, float(np.sum(w)))
        probs = (1.0 - self.gamma_explore) * (w / w_sum) + (self.gamma_explore / float(k))
        return probs / float(np.sum(probs))

    def select_intervention(
        self, context: Sequence[float], rng: np.random.Generator
    ) -> OuterIntervention:
        probs = self._compute_probs()
        self._last_probs = probs
        chosen = int(rng.choice(len(self.arms), p=probs))
        return self.arms[chosen]

    def update(
        self,
        context: Sequence[float],
        intervention: OuterIntervention,
        reward: float,
        cost: float,
        *,
        lyapunov_drift: float = 0.0,
    ) -> Dict[str, float]:
        idx = int(intervention.arm_index)
        k = len(self.arms)
        # Normalize net utility cleanly into [0, 1] for Exp3 stability
        net_u = max(0.0, min(1.0, float(reward) - self.cost_weight * float(cost)))
        p_i = max(1e-6, float(self._last_probs[idx]))
        est_r = net_u / p_i
        self.log_weights[idx] += (self.gamma_explore / float(k)) * est_r
        return {"dual_multiplier_nu": 0.0}

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "gamma_explore": self.gamma_explore,
            "num_arms": len(self.arms),
        }
