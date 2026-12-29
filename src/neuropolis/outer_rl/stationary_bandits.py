"""
Stationary Stochastic Bandits (`UCB1Controller` & `LinUCBOFULController`).

Pure-NumPy implementations following Lattimore & Szepesvári (2020) [VERIFY]:
  - `UCB1Controller`: Finite-time Upper Confidence Bound over discrete `OuterIntervention` arms.
  - `LinUCBOFULController`: Contextual Ridge-regression OFUL / LinUCB with exact
    Sherman-Morrison O(d^2) inverse-covariance updates over `[lambda_t, markup_bin, stress]`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Sequence
import numpy as np

from neuropolis.core.contracts import OuterIntervention
from neuropolis.outer_rl.lyapunov import BehavioralLyapunovPotential


def build_default_intervention_arms(
    candidate_gammas: Sequence[float] = (0.0, 4.0, 6.0, 8.0, 12.0),
    vector_key: Literal[
        "appraisal", "action_reject", "action_reject_orth", "placebo", "adjacent", "noop"
    ] = "action_reject",
    alpha_pasta: float = 1.0,
    lyapunov: Optional[BehavioralLyapunovPotential] = None,
) -> List[OuterIntervention]:
    lyap = lyapunov if lyapunov is not None else BehavioralLyapunovPotential()
    arms: List[OuterIntervention] = []
    for idx, g_val in enumerate(candidate_gammas):
        v_key: Literal[
            "appraisal", "action_reject", "action_reject_orth", "placebo", "adjacent", "noop"
        ] = "noop" if abs(float(g_val)) <= 1e-9 else vector_key
        raw = OuterIntervention(
            gamma=float(g_val),
            alpha_pasta=float(alpha_pasta),
            vector_key=v_key,
            arm_index=idx,
        )
        arms.append(
            raw.model_copy(update={"intervention_cost": lyap.compute_intervention_cost(raw)})
        )
    return arms


class UCB1Controller:
    """Classic UCB1 stochastic bandit over discrete steering intervention arms."""

    plugin_name: str = "ucb1"
    plugin_version: str = "3.2.0"

    def __init__(
        self,
        arms: Optional[Sequence[OuterIntervention]] = None,
        *,
        candidate_gammas: Sequence[float] = (0.0, 4.0, 6.0, 8.0, 12.0),
        vector_key: Literal[
            "appraisal", "action_reject", "action_reject_orth", "placebo", "adjacent", "noop"
        ] = "action_reject",
        exploration_c: float = 1.0,
        cost_weight: float = 0.15,
    ) -> None:
        self.arms: List[OuterIntervention] = (
            list(arms)
            if arms is not None
            else build_default_intervention_arms(candidate_gammas, vector_key=vector_key)
        )
        self.exploration_c: float = float(exploration_c)
        self.cost_weight: float = float(cost_weight)
        self.reset()

    def reset(self) -> None:
        k = len(self.arms)
        self.counts = np.zeros((k,), dtype=np.int64)
        self.reward_sums = np.zeros((k,), dtype=np.float64)
        self.total_steps: int = 0

    def select_intervention(
        self, context: Sequence[float], rng: np.random.Generator
    ) -> OuterIntervention:
        self.total_steps += 1
        unpulled = [i for i, cnt in enumerate(self.counts) if cnt == 0]
        if unpulled:
            return self.arms[unpulled[0]]

        means = self.reward_sums / np.maximum(1, self.counts)
        bonuses = self.exploration_c * np.sqrt(
            (2.0 * math.log(max(2, self.total_steps))) / self.counts.astype(np.float64)
        )
        scores = means + bonuses
        best_idx = int(np.argmax(scores))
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
        idx = int(intervention.arm_index)
        net_u = float(reward) - self.cost_weight * float(cost)
        self.counts[idx] += 1
        self.reward_sums[idx] += net_u
        return {"dual_multiplier_nu": 0.0}

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "num_arms": len(self.arms),
            "exploration_c": self.exploration_c,
        }


class LinUCBOFULController:
    """Contextual LinUCB / OFUL controller with Sherman-Morrison O(d^2) updates."""

    plugin_name: str = "linucb_oful"
    plugin_version: str = "3.2.0"

    def __init__(
        self,
        context_dim: int = 4,
        arms: Optional[Sequence[OuterIntervention]] = None,
        *,
        candidate_gammas: Sequence[float] = (0.0, 4.0, 6.0, 8.0, 12.0),
        vector_key: Literal[
            "appraisal", "action_reject", "action_reject_orth", "placebo", "adjacent", "noop"
        ] = "action_reject",
        alpha_conf: float = 0.85,
        ridge_lambda: float = 1.0,
        cost_weight: float = 0.15,
    ) -> None:
        self.context_dim: int = max(2, int(context_dim))
        self.arms: List[OuterIntervention] = (
            list(arms)
            if arms is not None
            else build_default_intervention_arms(candidate_gammas, vector_key=vector_key)
        )
        self.alpha_conf: float = float(alpha_conf)
        self.ridge_lambda: float = max(1e-4, float(ridge_lambda))
        self.cost_weight: float = float(cost_weight)
        self.reset()

    def reset(self) -> None:
        k = len(self.arms)
        d = self.context_dim
        self.a_inv: List[np.ndarray] = [
            (1.0 / self.ridge_lambda) * np.eye(d, dtype=np.float64) for _ in range(k)
        ]
        self.b_vec: List[np.ndarray] = [np.zeros((d,), dtype=np.float64) for _ in range(k)]
        self.counts = np.zeros((k,), dtype=np.int64)

    def _featurize(self, context: Sequence[float]) -> np.ndarray:
        vals = [1.0] + [float(x) for x in context[: self.context_dim - 1]]
        if len(vals) < self.context_dim:
            vals.extend([0.0] * (self.context_dim - len(vals)))
        return np.asarray(vals, dtype=np.float64)

    def select_intervention(
        self, context: Sequence[float], rng: np.random.Generator
    ) -> OuterIntervention:
        x = self._featurize(context)
        best_idx = 0
        best_ucb = -1e18
        for idx in range(len(self.arms)):
            a_inv_i = self.a_inv[idx]
            theta_i = a_inv_i @ self.b_vec[idx]
            pred = float(np.dot(theta_i, x))
            quad = max(0.0, float(x @ (a_inv_i @ x)))
            ucb = pred + self.alpha_conf * math.sqrt(quad)
            if ucb > best_ucb:
                best_ucb = ucb
                best_idx = idx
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
        idx = int(intervention.arm_index)
        x = self._featurize(context)
        net_u = float(reward) - self.cost_weight * float(cost)

        # Sherman-Morrison exact rank-1 inverse update: A_new^{-1} = A^{-1} - (A^{-1} x x^T A^{-1}) / (1 + x^T A^{-1} x)
        a_inv = self.a_inv[idx]
        ax = a_inv @ x
        denom = 1.0 + float(np.dot(x, ax))
        if denom > 1e-12:
            self.a_inv[idx] = a_inv - np.outer(ax, ax) / denom
        self.b_vec[idx] = self.b_vec[idx] + net_u * x
        self.counts[idx] += 1
        return {"dual_multiplier_nu": 0.0}

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "context_dim": self.context_dim,
            "num_arms": len(self.arms),
            "alpha_conf": self.alpha_conf,
        }
