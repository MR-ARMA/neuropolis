"""
Fixed-Dose Probe-Gated Heuristic Outer Controller (`FixedGammaHeuristicController`).

Wraps Neuropolis v3.1/v3.2 fixed-gamma behavior cleanly behind `IOuterRLController`
for head-to-head regret and Lyapunov-cost comparison against online learning controllers.
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Sequence
import numpy as np

from neuropolis.core.contracts import OuterIntervention
from neuropolis.outer_rl.lyapunov import BehavioralLyapunovPotential


class FixedGammaHeuristicController:
    """Static fixed-arm heuristic controller implementing `IOuterRLController`."""

    plugin_name: str = "fixed_gamma_heuristic"
    plugin_version: str = "3.2.0"

    def __init__(
        self,
        gamma: float = 6.0,
        alpha_pasta: float = 1.0,
        vector_key: Literal[
            "appraisal", "action_reject", "action_reject_orth", "placebo", "adjacent", "noop"
        ] = "action_reject",
        lyapunov: BehavioralLyapunovPotential | None = None,
    ) -> None:
        self.lyapunov = lyapunov if lyapunov is not None else BehavioralLyapunovPotential()
        base = OuterIntervention(
            gamma=float(gamma),
            alpha_pasta=float(alpha_pasta),
            vector_key=vector_key,
            arm_index=0,
        )
        self._fixed_intervention = base.model_copy(
            update={"intervention_cost": self.lyapunov.compute_intervention_cost(base)}
        )

    def select_intervention(
        self, context: Sequence[float], rng: np.random.Generator
    ) -> OuterIntervention:
        return self._fixed_intervention

    def update(
        self,
        context: Sequence[float],
        intervention: OuterIntervention,
        reward: float,
        cost: float,
        *,
        lyapunov_drift: float = 0.0,
    ) -> Dict[str, float]:
        return {"dual_multiplier_nu": 0.0}

    def reset(self) -> None:
        return None

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "fixed_intervention": self._fixed_intervention.model_dump(mode="json"),
        }
