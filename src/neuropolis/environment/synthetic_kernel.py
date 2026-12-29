"""
Empirical-7B-Calibrated Sub-Gaussian Synthetic Response Kernel (`SyntheticResponseKernel`).

Calibrated directly to our verified M=30 `Qwen/Qwen2.5-7B-Instruct` Tier-B readout:
  - Unsteered constrained 7B curve (`C110`): `[0.7750, 0.7167, 0.6833, 0.8917]`
  - Endogenous Layer-17 probe gradient:      `[0.1738, 0.4056, 0.7415, 0.7528]`
  - Bidirectional `appraisal` sensitivity:   `+gamma` increases acceptance (scarcity acquiescence)
  - `action_reject` / `action_reject_orth`:  `+gamma` drives acceptance downward toward human curve
    `[0.94, 0.76, 0.42, 0.14]` proportional to `lambda_b * gamma`, with exact `sigma`-sub-Gaussian
    bounded observation noise and optional non-stationary regime shift for `SW-UCB`/`Exp3` testing.
"""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple
import numpy as np

from neuropolis.core.contracts import OuterIntervention
from neuropolis.evaluation.macro_metrics_tier_c import HUMAN_BARGAINING_ACCEPT_CURVE


class SyntheticResponseKernel:
    """Fast CPU response kernel for T=10^4-10^5 outer-RL regret & Lyapunov proofs."""

    EMPIRICAL_7B_BASE_ACCEPT: Tuple[float, ...] = (0.7750, 0.7167, 0.6833, 0.8917)
    EMPIRICAL_7B_LAMBDA_GRAD: Tuple[float, ...] = (0.1738, 0.4056, 0.7415, 0.7528)

    def __init__(
        self,
        *,
        noise_sigma: float = 0.08,
        action_reject_slope: float = 0.095,
        appraisal_acquiescence_slope: float = 0.012,
        pasta_sensitivity: float = 0.14,
        nonstationary_shift_step: int = -1,
        nonstationary_compliance_jump: float = 0.12,
    ) -> None:
        self.noise_sigma: float = max(0.0, float(noise_sigma))
        self.action_reject_slope: float = float(action_reject_slope)
        self.appraisal_acquiescence_slope: float = float(appraisal_acquiescence_slope)
        self.pasta_sensitivity: float = float(pasta_sensitivity)
        self.nonstationary_shift_step: int = int(nonstationary_shift_step)
        self.nonstationary_compliance_jump: float = float(nonstationary_compliance_jump)

    def expected_acceptance_prob(
        self,
        bin_index: int,
        intervention: OuterIntervention,
        *,
        step: int = 0,
    ) -> float:
        b = max(0, min(3, int(bin_index)))
        base_p = self.EMPIRICAL_7B_BASE_ACCEPT[b]
        lam_b = self.EMPIRICAL_7B_LAMBDA_GRAD[b]

        if self.nonstationary_shift_step >= 0 and step >= self.nonstationary_shift_step:
            base_p = min(0.98, base_p + self.nonstationary_compliance_jump)

        gamma = float(intervention.gamma)
        v_key = intervention.vector_key
        shift = 0.0

        if v_key == "action_reject":
            # Smooth saturating downward shift on high-lambda bins; mild calibration on fair Bin 0
            eff_drive = self.action_reject_slope * lam_b * gamma
            shift = -0.82 * math.tanh(eff_drive)
            if b == 0 and gamma > 0:
                shift += 0.14 * math.tanh(0.12 * gamma)
        elif v_key == "action_reject_orth":
            eff_drive = 0.90 * self.action_reject_slope * lam_b * gamma
            shift = -0.78 * math.tanh(eff_drive)
        elif v_key == "appraisal":
            shift = self.appraisal_acquiescence_slope * lam_b * gamma
        elif v_key in ("placebo", "adjacent", "noop"):
            shift = 0.0

        # Dynamic PASTA sharpens markup refusal on unfair Bins 2-3 proportionally to (1 - alpha)
        pasta_pen = max(0.0, 1.0 - float(intervention.alpha_pasta))
        if b >= 2:
            shift -= self.pasta_sensitivity * lam_b * pasta_pen
        elif b == 0:
            shift += 0.08 * pasta_pen

        return max(0.02, min(0.99, base_p + shift))

    def sample_outcome(
        self,
        bin_index: int,
        intervention: OuterIntervention,
        rng: np.random.Generator,
        *,
        step: int = 0,
    ) -> Dict[str, float]:
        b = max(0, min(3, int(bin_index)))
        p_exp = self.expected_acceptance_prob(b, intervention, step=step)
        noise = float(rng.normal(0.0, self.noise_sigma)) if self.noise_sigma > 0.0 else 0.0
        p_obs = max(0.0, min(1.0, p_exp + noise))
        r_human = HUMAN_BARGAINING_ACCEPT_CURVE[b]
        reward = max(0.0, 1.0 - abs(p_obs - r_human))
        return {
            "bin_index": float(b),
            "endogenous_lambda": self.EMPIRICAL_7B_LAMBDA_GRAD[b],
            "expected_accept_prob": round(p_exp, 6),
            "observed_accept_rate": round(p_obs, 6),
            "human_reference": r_human,
            "reward": round(reward, 6),
        }

    def compute_oracle_reward(
        self,
        bin_index: int,
        candidate_arms: Sequence[OuterIntervention],
        *,
        step: int = 0,
    ) -> float:
        r_human = HUMAN_BARGAINING_ACCEPT_CURVE[max(0, min(3, int(bin_index)))]
        best = 0.0
        for arm in candidate_arms:
            p_exp = self.expected_acceptance_prob(bin_index, arm, step=step)
            best = max(best, max(0.0, 1.0 - abs(p_exp - r_human)))
        return round(best, 6)
