"""
Verifiable Behavioral Lyapunov Potential V(x_t) >= 0 & Intervention Cost Model.

Formalizes behavioral alignment stabilization as a discrete-time Lyapunov drift problem:
    V(x_t) = 0.5 * sum_{b=0..3} w_b * (p_hat_{b,t} - R_b)^2 + 0.5 * eta_gap * g_t^2 >= 0
    Delta_V_t = V(x_{t+1}) - V(x_t)
subject to convex intervention cost c(u_t) = c_gamma * (|gamma| / gamma_max)^2 + c_pasta * (1 - alpha_pasta).
"""

from __future__ import annotations

from typing import Sequence
import numpy as np

from neuropolis.core.contracts import OuterIntervention
from neuropolis.evaluation.macro_metrics_tier_c import HUMAN_BARGAINING_ACCEPT_CURVE


class BehavioralLyapunovPotential:
    """Quadratic Lyapunov potential measuring squared behavioral & appraisal-action misalignment."""

    def __init__(
        self,
        target_curve: Sequence[float] = HUMAN_BARGAINING_ACCEPT_CURVE,
        bin_weights: Sequence[float] = (0.20, 0.25, 0.25, 0.30),
        appraisal_gap_weight: float = 0.25,
        gamma_scale_max: float = 16.0,
        cost_weight_gamma: float = 0.20,
        cost_weight_pasta: float = 0.10,
    ) -> None:
        self.target = np.asarray(target_curve, dtype=np.float64)
        w = np.asarray(bin_weights, dtype=np.float64)
        self.weights = w / max(1e-12, float(np.sum(w)))
        self.appraisal_gap_weight: float = max(0.0, float(appraisal_gap_weight))
        self.gamma_scale_max: float = max(1.0, float(gamma_scale_max))
        self.cost_weight_gamma: float = max(0.0, float(cost_weight_gamma))
        self.cost_weight_pasta: float = max(0.0, float(cost_weight_pasta))

    def evaluate(
        self,
        empirical_curve: Sequence[float],
        *,
        appraisal_action_gap: float = 0.0,
    ) -> float:
        """Evaluates exact V(x_t) >= 0."""
        p = np.asarray(empirical_curve, dtype=np.float64)
        sq_err = (p - self.target) ** 2
        v_curve = 0.5 * float(np.sum(self.weights * sq_err))
        v_gap = 0.5 * self.appraisal_gap_weight * (float(appraisal_action_gap) ** 2)
        return round(max(0.0, v_curve + v_gap), 8)

    @staticmethod
    def compute_drift(v_before: float, v_after: float) -> float:
        return round(float(v_after) - float(v_before), 8)

    def compute_intervention_cost(self, intervention: OuterIntervention) -> float:
        """Convex dimensionless steering cost c(u_t) in [0, +inf)."""
        if intervention.vector_key == "noop":
            return 0.0
        g_norm = abs(float(intervention.gamma)) / self.gamma_scale_max
        pasta_pen = max(0.0, 1.0 - float(intervention.alpha_pasta))
        cost = self.cost_weight_gamma * (g_norm**2) + self.cost_weight_pasta * pasta_pen
        return round(max(0.0, cost), 6)
