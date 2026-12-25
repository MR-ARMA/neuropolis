"""
Optimization Telemetry & Empirical Sub-Gaussian Noise Estimator (`OptimizationTelemetryLogger`).

Logs normalized rewards, intervention costs, constraint violations, Lyapunov drift,
cumulative regret R_T, and cross-seed empirical noise estimate sigma_hat.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence
import numpy as np

from neuropolis.core.contracts import OptimizationStepTelemetry


class OptimizationTelemetryLogger:
    """In-memory and disk-exportable telemetry recorder for outer RL / bandit runs."""

    def __init__(self, algorithm: str) -> None:
        self.algorithm: str = str(algorithm)
        self.rows: List[OptimizationStepTelemetry] = []
        self._cum_regret: float = 0.0
        self._cum_cost: float = 0.0
        self._cum_violations: float = 0.0

    def record_step(
        self,
        *,
        step: int,
        agent_id: str,
        arm_index: int,
        reward: float,
        oracle_reward: float,
        intervention_cost: float,
        lyapunov_v_before: float,
        lyapunov_v_after: float,
        drift_target_delta: float = 0.0,
        dual_multiplier_nu: float = 0.0,
        artifact_id: str | None = None,
        parent_artifact_ids: Sequence[str] | None = None,
    ) -> OptimizationStepTelemetry:
        inst_regret = max(0.0, float(oracle_reward) - float(reward))
        self._cum_regret += inst_regret
        self._cum_cost += float(intervention_cost)

        delta_v = float(lyapunov_v_after) - float(lyapunov_v_before)
        violation = max(0.0, delta_v + float(drift_target_delta))
        self._cum_violations += violation

        row = OptimizationStepTelemetry(
            step=int(step),
            agent_id=str(agent_id),
            algorithm=self.algorithm,
            arm_index=int(arm_index),
            reward=round(float(reward), 6),
            intervention_cost=round(float(intervention_cost), 6),
            constraint_violation=round(violation, 6),
            lyapunov_v_before=round(float(lyapunov_v_before), 6),
            lyapunov_v_after=round(float(lyapunov_v_after), 6),
            lyapunov_drift_delta_v=round(delta_v, 6),
            dual_multiplier_nu=round(float(dual_multiplier_nu), 6),
            cumulative_regret=round(self._cum_regret, 6),
            artifact_id=artifact_id,
            parent_artifact_ids=list(parent_artifact_ids or []),
        )
        self.rows.append(row)
        return row

    def summarize(self) -> Dict[str, Any]:
        if not self.rows:
            return {
                "algorithm": self.algorithm,
                "steps": 0,
                "mean_reward": 0.0,
                "mean_cost": 0.0,
                "final_cumulative_regret": 0.0,
                "mean_regret_per_step": 0.0,
                "early_regret_rate": 0.0,
                "late_regret_rate": 0.0,
                "initial_lyapunov_v": 0.0,
                "final_lyapunov_v": 0.0,
                "mean_lyapunov_drift": 0.0,
                "mean_constraint_violation": 0.0,
                "empirical_reward_sigma_hat": 0.0,
            }

        n = len(self.rows)
        rewards = np.asarray([r.reward for r in self.rows], dtype=np.float64)
        costs = np.asarray([r.intervention_cost for r in self.rows], dtype=np.float64)
        drifts = np.asarray([r.lyapunov_drift_delta_v for r in self.rows], dtype=np.float64)
        viols = np.asarray([r.constraint_violation for r in self.rows], dtype=np.float64)

        q = max(1, n // 4)
        early_reg = self.rows[q - 1].cumulative_regret / float(q)
        late_reg = (self.rows[-1].cumulative_regret - self.rows[n - q - 1].cumulative_regret) / float(
            max(1, q)
        )
        # Empirical sub-Gaussian proxy: within-tail reward std dev
        sigma_hat = float(np.std(rewards[-q:], ddof=1)) if q > 1 else 0.0

        return {
            "algorithm": self.algorithm,
            "steps": n,
            "mean_reward": round(float(np.mean(rewards)), 6),
            "mean_cost": round(float(np.mean(costs)), 6),
            "final_cumulative_regret": round(self._cum_regret, 6),
            "mean_regret_per_step": round(self._cum_regret / float(n), 6),
            "early_regret_rate": round(early_reg, 6),
            "late_regret_rate": round(late_reg, 6),
            "initial_lyapunov_v": self.rows[0].lyapunov_v_before,
            "final_lyapunov_v": self.rows[-1].lyapunov_v_after,
            "mean_lyapunov_drift": round(float(np.mean(drifts)), 6),
            "mean_constraint_violation": round(float(np.mean(viols)), 6),
            "empirical_reward_sigma_hat": round(sigma_hat, 6),
        }

    def export_csv(self, output_path: str | Path) -> str:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if not self.rows:
            return str(out_p)
        dumped = [r.model_dump(mode="json") for r in self.rows]
        fields = [k for k in dumped[0].keys() if k != "parent_artifact_ids"]
        with open(out_p, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for row in dumped:
                writer.writerow({k: row[k] for k in fields})
        return str(out_p)

    def export_json(self, output_path: str | Path) -> str:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as fh:
            json.dump(self.summarize(), fh, indent=2, allow_nan=False)
        return str(out_p)
