"""
Primal-Dual Lyapunov Drift-Plus-Penalty Controller (`PrimalDualLyapunovController`).

Minimizes expected steering intervention cost `c(u_t)` subject to the Lyapunov
stability constraint `E[V(x_{t+1}) - V(x_t)] <= -delta_target` using an online
dual multiplier `nu_t >= 0` paired with contextual linear UCB reward & drift estimators:

  Primal step:  a_t = argmax_a [ UCB_r(x_t, a) - lambda_cost * c(u_a) - nu_t * LCB_drift(x_t, a) ]
  Dual step:    nu_{t+1} = clip( nu_t + eta_nu * (Delta_V_t + delta_target), 0.0, nu_max )
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Sequence
import numpy as np

from neuropolis.core.contracts import OuterIntervention
from neuropolis.outer_rl.stationary_bandits import build_default_intervention_arms


class PrimalDualLyapunovController:
    """Constrained Primal-Dual Lyapunov Drift-Plus-Penalty controller (`IOuterRLController`)."""

    plugin_name: str = "primal_dual_lyapunov"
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
        alpha_conf: float = 0.75,
        ridge_lambda: float = 1.0,
        cost_weight: float = 0.25,
        drift_target_delta: float = 0.002,
        dual_step_size_eta: float = 0.50,
        nu_init: float = 1.0,
        nu_max: float = 20.0,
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
        self.drift_target_delta: float = float(drift_target_delta)
        self.dual_step_size_eta: float = max(1e-4, float(dual_step_size_eta))
        self.nu_init: float = max(0.0, float(nu_init))
        self.nu_max: float = max(1.0, float(nu_max))
        self.reset()

    def reset(self) -> None:
        k = len(self.arms)
        d = self.context_dim
        self.a_inv: List[np.ndarray] = [
            (1.0 / self.ridge_lambda) * np.eye(d, dtype=np.float64) for _ in range(k)
        ]
        self.b_reward: List[np.ndarray] = [np.zeros((d,), dtype=np.float64) for _ in range(k)]
        self.b_drift: List[np.ndarray] = [np.zeros((d,), dtype=np.float64) for _ in range(k)]
        self.counts = np.zeros((k,), dtype=np.int64)
        self.nu: float = self.nu_init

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
        best_score = -1e18

        for idx, arm in enumerate(self.arms):
            a_inv_i = self.a_inv[idx]
            theta_r = a_inv_i @ self.b_reward[idx]
            theta_d = a_inv_i @ self.b_drift[idx]

            rad = self.alpha_conf * math.sqrt(max(0.0, float(x @ (a_inv_i @ x))))
            ucb_reward = float(np.dot(theta_r, x)) + rad
            lcb_drift = float(np.dot(theta_d, x)) - rad

            # Drift-Plus-Penalty Lagrangian maximization
            lagrangian = (
                ucb_reward
                - self.cost_weight * float(arm.intervention_cost)
                - self.nu * lcb_drift
            )
            if lagrangian > best_score:
                best_score = lagrangian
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

        a_inv = self.a_inv[idx]
        ax = a_inv @ x
        denom = 1.0 + float(np.dot(x, ax))
        if denom > 1e-12:
            self.a_inv[idx] = a_inv - np.outer(ax, ax) / denom

        self.b_reward[idx] = self.b_reward[idx] + float(reward) * x
        self.b_drift[idx] = self.b_drift[idx] + float(lyapunov_drift) * x
        self.counts[idx] += 1

        # Projected dual ascent on Lyapunov stability constraint: Delta_V_t + delta <= 0
        self.nu = max(
            0.0,
            min(
                self.nu_max,
                self.nu + self.dual_step_size_eta * (float(lyapunov_drift) + self.drift_target_delta),
            ),
        )
        return {"dual_multiplier_nu": round(self.nu, 6)}

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "num_arms": len(self.arms),
            "cost_weight": self.cost_weight,
            "drift_target_delta": self.drift_target_delta,
            "current_nu": round(self.nu, 6),
        }
