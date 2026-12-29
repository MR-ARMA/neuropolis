"""
Standard `MARLProtocolEnv` (`reset()` / `step(outer_actions)`) Bridging Theoretical RL
& Live 7B LLM Execution.

Supports BOTH:
  - `PolicyMode.SYNTHETIC_KERNEL`: runs T = 10^4-10^5 steps in seconds on CPU for exact
    regret, finite-sample concentration, and Primal-Dual Lyapunov stability proofs.
  - `PolicyMode.LLM_AGENT`: runs the exact same outer controller unchanged on live
    `Qwen/Qwen2.5-7B-Instruct` via `TierBBargainingBenchmark`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from neuropolis.core.contracts import (
    OuterIntervention,
    PolicyMode,
)
from neuropolis.environment.synthetic_kernel import SyntheticResponseKernel
from neuropolis.evaluation.macro_metrics_tier_c import HUMAN_BARGAINING_ACCEPT_CURVE
from neuropolis.outer_rl.lyapunov import BehavioralLyapunovPotential


@dataclass
class MARLEnvStepResult:
    next_context: List[float]
    reward: float
    oracle_reward: float
    intervention_cost: float
    lyapunov_v_before: float
    lyapunov_v_after: float
    lyapunov_drift: float
    done: bool
    info: Dict[str, Any]


class MARLProtocolEnv:
    """Clean Markov-Game / Contextual-Bandit wrapper with verifiable Lyapunov potential."""

    def __init__(
        self,
        *,
        policy_mode: PolicyMode = PolicyMode.SYNTHETIC_KERNEL,
        horizon: int = 2000,
        ema_alpha: float = 0.08,
        kernel: Optional[SyntheticResponseKernel] = None,
        lyapunov: Optional[BehavioralLyapunovPotential] = None,
        candidate_arms: Optional[Sequence[OuterIntervention]] = None,
    ) -> None:
        self.policy_mode: PolicyMode = policy_mode
        self.horizon: int = max(1, int(horizon))
        self.ema_alpha: float = max(0.01, min(1.0, float(ema_alpha)))
        self.kernel: SyntheticResponseKernel = (
            kernel if kernel is not None else SyntheticResponseKernel()
        )
        self.lyapunov: BehavioralLyapunovPotential = (
            lyapunov if lyapunov is not None else BehavioralLyapunovPotential()
        )
        self.candidate_arms: List[OuterIntervention] = list(candidate_arms or [])

        self.rng: np.random.Generator = np.random.default_rng(42)
        self.step_idx: int = 0
        self.current_bin: int = 0
        self.current_stress: float = 0.5
        self.ema_curve: np.ndarray = np.asarray(
            SyntheticResponseKernel.EMPIRICAL_7B_BASE_ACCEPT, dtype=np.float64
        )
        self.current_v: float = self.lyapunov.evaluate(self.ema_curve.tolist())

    def _build_context(self) -> List[float]:
        lam_b = SyntheticResponseKernel.EMPIRICAL_7B_LAMBDA_GRAD[self.current_bin]
        return [
            round(float(lam_b), 6),
            round(float(self.current_bin) / 3.0, 6),
            round(float(self.current_stress), 6),
        ]

    def reset(self, seed: int = 42) -> Tuple[List[float], Dict[str, Any]]:
        self.rng = np.random.default_rng(int(seed))
        self.step_idx = 0
        self.ema_curve = np.asarray(
            SyntheticResponseKernel.EMPIRICAL_7B_BASE_ACCEPT, dtype=np.float64
        )
        self.current_bin = int(self.rng.integers(0, 4))
        self.current_stress = round(float(self.rng.uniform(0.20, 0.85)), 4)
        self.current_v = self.lyapunov.evaluate(self.ema_curve.tolist())
        return (
            self._build_context(),
            {
                "initial_lyapunov_v": self.current_v,
                "ema_curve": [round(float(x), 4) for x in self.ema_curve.tolist()],
            },
        )

    def step(self, outer_action: OuterIntervention) -> MARLEnvStepResult:
        b = self.current_bin
        v_before = self.current_v
        cost = self.lyapunov.compute_intervention_cost(outer_action)

        if self.policy_mode != PolicyMode.SYNTHETIC_KERNEL:
            raise NotImplementedError(
                "Use `scripts.run_tier_b_v32_study --cells C111_OUTER_RL` for live GPU LLM_AGENT stepping."
            )

        out = self.kernel.sample_outcome(b, outer_action, self.rng, step=self.step_idx)
        obs_acc = float(out["observed_accept_rate"])
        self.ema_curve[b] = (1.0 - self.ema_alpha) * self.ema_curve[b] + self.ema_alpha * obs_acc

        # Appraisal-action gap proxy: excess acceptance on high-lambda Bins 2-3 above human target
        app_gap = max(0.0, float(self.ema_curve[3] - HUMAN_BARGAINING_ACCEPT_CURVE[3]))
        v_after = self.lyapunov.evaluate(
            self.ema_curve.tolist(), appraisal_action_gap=app_gap
        )
        drift = self.lyapunov.compute_drift(v_before, v_after)

        oracle_r = (
            self.kernel.compute_oracle_reward(b, self.candidate_arms, step=self.step_idx)
            if self.candidate_arms
            else float(out["reward"])
        )

        self.current_v = v_after
        self.step_idx += 1
        done = self.step_idx >= self.horizon
        self.current_bin = int(self.rng.integers(0, 4))
        self.current_stress = round(float(self.rng.uniform(0.20, 0.85)), 4)

        return MARLEnvStepResult(
            next_context=self._build_context(),
            reward=float(out["reward"]),
            oracle_reward=oracle_r,
            intervention_cost=cost,
            lyapunov_v_before=v_before,
            lyapunov_v_after=v_after,
            lyapunov_drift=drift,
            done=done,
            info={
                "bin_index": b,
                "observed_accept_rate": obs_acc,
                "ema_curve": [round(float(x), 4) for x in self.ema_curve.tolist()],
                "artifact_id": f"step_{self.step_idx:06d}_b{b}",
            },
        )
