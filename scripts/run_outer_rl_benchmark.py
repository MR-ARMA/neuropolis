"""
Fast CPU Regret & Lyapunov Drift Stabilization Benchmark (`scripts/run_outer_rl_benchmark.py`).

Evaluates all 6 outer RL controllers (`fixed_gamma_heuristic`, `ucb1`, `linucb_oful`,
`sw_ucb`, `exp3`, `primal_dual_lyapunov`) on the empirical-7B-calibrated `SYNTHETIC_KERNEL`
across multiple CRN seeds, exporting `outer_rl_summary.csv`, `outer_rl_report.json`,
and a 300-DPI publication figure (`fig_regret_and_lyapunov.png/.pdf`).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neuropolis.core.contracts import PolicyMode
from neuropolis.core.protocols import IOuterRLController
from neuropolis.environment.marl_env import MARLProtocolEnv
from neuropolis.environment.synthetic_kernel import SyntheticResponseKernel
from neuropolis.outer_rl.heuristics import FixedGammaHeuristicController
from neuropolis.outer_rl.lyapunov import BehavioralLyapunovPotential
from neuropolis.outer_rl.nonstationary_bandits import (
    Exp3Controller,
    SlidingWindowUCBController,
)
from neuropolis.outer_rl.primal_dual_lyapunov import PrimalDualLyapunovController
from neuropolis.outer_rl.stationary_bandits import (
    LinUCBOFULController,
    UCB1Controller,
    build_default_intervention_arms,
)
from neuropolis.outer_rl.telemetry import OptimizationTelemetryLogger


def _make_controller(
    algo_name: str,
    arms: Sequence[Any],
    lyapunov: BehavioralLyapunovPotential,
    drift_delta: float,
) -> IOuterRLController:
    if algo_name == "fixed_gamma_heuristic":
        mid_arm = arms[min(len(arms) - 1, 2)]
        return FixedGammaHeuristicController(
            gamma=mid_arm.gamma,
            alpha_pasta=mid_arm.alpha_pasta,
            vector_key=mid_arm.vector_key,
            lyapunov=lyapunov,
        )
    if algo_name == "ucb1":
        return UCB1Controller(arms=arms)
    if algo_name == "linucb_oful":
        return LinUCBOFULController(context_dim=4, arms=arms)
    if algo_name == "sw_ucb":
        return SlidingWindowUCBController(arms=arms, window_size=250)
    if algo_name == "exp3":
        return Exp3Controller(arms=arms, gamma_explore=0.08)
    if algo_name == "primal_dual_lyapunov":
        return PrimalDualLyapunovController(
            context_dim=4, arms=arms, drift_target_delta=drift_delta
        )
    raise ValueError(f"Unknown outer_rl algorithm '{algo_name}'.")


def _plot_regret_and_lyapunov(
    regret_curves: Dict[str, np.ndarray],
    lyap_curves: Dict[str, np.ndarray],
    out_dir: Path,
) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)
    for algo, curve in regret_curves.items():
        ax1.plot(np.arange(1, len(curve) + 1), curve, label=algo, linewidth=1.8)
    ax1.set_title("(A) Cumulative Regret $R_T$ (Empirical-7B Synthetic Kernel)")
    ax1.set_xlabel("Decision Step $t$")
    ax1.set_ylabel("Cumulative Regret $R_t$")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5)

    for algo, v_curve in lyap_curves.items():
        ax2.plot(np.arange(1, len(v_curve) + 1), v_curve, label=algo, linewidth=1.8)
    ax2.set_title("(B) Behavioral Lyapunov Potential $V(x_t)$ Stabilization")
    ax2.set_xlabel("Decision Step $t$")
    ax2.set_ylabel("Lyapunov Potential $V(x_t)$")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    out_png = out_dir / "fig_regret_and_lyapunov.png"
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_dir / "fig_regret_and_lyapunov.pdf", bbox_inches="tight")
    plt.close(fig)
    return str(out_png)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Neuropolis v3.2 Outer-RL Regret & Lyapunov Drift Benchmark"
    )
    parser.add_argument(
        "--config", type=str, default="configs/ye_collab/ye_drift_control.yaml"
    )
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--seeds", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default="results/outer_rl_benchmark")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.time()
    args = parse_args(argv)
    with open(args.config, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    horizon = int(args.horizon if args.horizon is not None else raw["horizon_steps"])
    n_seeds = int(args.seeds if args.seeds is not None else raw["num_seeds"])
    master_seed = int(raw["master_seed"])
    k_cfg = raw["kernel"]
    l_cfg = raw["lyapunov"]
    algos: List[str] = list(raw["algorithms"])

    lyapunov = BehavioralLyapunovPotential(
        bin_weights=l_cfg["bin_weights"],
        appraisal_gap_weight=l_cfg["appraisal_gap_weight"],
        gamma_scale_max=l_cfg["gamma_scale_max"],
        cost_weight_gamma=l_cfg["cost_weight_gamma"],
        cost_weight_pasta=l_cfg["cost_weight_pasta"],
    )
    arms = build_default_intervention_arms(
        candidate_gammas=raw["candidate_gammas"],
        vector_key=raw["vector_key"],
        lyapunov=lyapunov,
    )
    kernel = SyntheticResponseKernel(
        noise_sigma=k_cfg["noise_sigma"],
        action_reject_slope=k_cfg["action_reject_slope"],
        appraisal_acquiescence_slope=k_cfg["appraisal_acquiescence_slope"],
        pasta_sensitivity=k_cfg["pasta_sensitivity"],
        nonstationary_shift_step=k_cfg["nonstationary_shift_step"],
        nonstationary_compliance_jump=k_cfg["nonstationary_compliance_jump"],
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: List[Dict[str, Any]] = []
    mean_regret_curves: Dict[str, np.ndarray] = {}
    mean_lyap_curves: Dict[str, np.ndarray] = {}

    for algo in algos:
        seed_summaries: List[Dict[str, Any]] = []
        reg_mat: List[np.ndarray] = []
        v_mat: List[np.ndarray] = []

        for m_i in range(n_seeds):
            seed_val = master_seed + m_i
            env = MARLProtocolEnv(
                policy_mode=PolicyMode.SYNTHETIC_KERNEL,
                horizon=horizon,
                kernel=kernel,
                lyapunov=lyapunov,
                candidate_arms=arms,
            )
            ctrl = _make_controller(algo, arms, lyapunov, float(l_cfg["drift_target_delta"]))
            logger = OptimizationTelemetryLogger(algorithm=algo)
            rng_ctrl = np.random.default_rng(seed_val + 999)

            ctx, _ = env.reset(seed=seed_val)
            prev_art: Optional[str] = None
            for step_t in range(1, horizon + 1):
                oi = ctrl.select_intervention(ctx, rng_ctrl)
                res = env.step(oi)
                upd = ctrl.update(
                    ctx, oi, res.reward, res.intervention_cost, lyapunov_drift=res.lyapunov_drift
                )
                art_id = str(res.info["artifact_id"])
                logger.record_step(
                    step=step_t,
                    agent_id="MacroController",
                    arm_index=oi.arm_index,
                    reward=res.reward,
                    oracle_reward=res.oracle_reward,
                    intervention_cost=res.intervention_cost,
                    lyapunov_v_before=res.lyapunov_v_before,
                    lyapunov_v_after=res.lyapunov_v_after,
                    drift_target_delta=float(l_cfg["drift_target_delta"]),
                    dual_multiplier_nu=float(upd.get("dual_multiplier_nu", 0.0)),
                    artifact_id=art_id,
                    parent_artifact_ids=([prev_art] if prev_art else []),
                )
                prev_art = art_id
                ctx = res.next_context

            seed_summaries.append(logger.summarize())
            reg_mat.append(np.asarray([r.cumulative_regret for r in logger.rows], dtype=np.float64))
            v_mat.append(np.asarray([r.lyapunov_v_after for r in logger.rows], dtype=np.float64))

        mean_regret_curves[algo] = np.mean(np.stack(reg_mat, axis=0), axis=0)
        mean_lyap_curves[algo] = np.mean(np.stack(v_mat, axis=0), axis=0)

        summary_rows.append(
            {
                "algorithm": algo,
                "n_seeds": n_seeds,
                "horizon_steps": horizon,
                "mean_reward": round(float(np.mean([s["mean_reward"] for s in seed_summaries])), 5),
                "mean_cost": round(float(np.mean([s["mean_cost"] for s in seed_summaries])), 5),
                "mean_final_regret": round(
                    float(np.mean([s["final_cumulative_regret"] for s in seed_summaries])), 3
                ),
                "early_regret_rate": round(
                    float(np.mean([s["early_regret_rate"] for s in seed_summaries])), 5
                ),
                "late_regret_rate": round(
                    float(np.mean([s["late_regret_rate"] for s in seed_summaries])), 5
                ),
                "initial_lyapunov_v": round(
                    float(np.mean([s["initial_lyapunov_v"] for s in seed_summaries])), 5
                ),
                "final_lyapunov_v": round(
                    float(np.mean([s["final_lyapunov_v"] for s in seed_summaries])), 5
                ),
                "mean_constraint_violation": round(
                    float(np.mean([s["mean_constraint_violation"] for s in seed_summaries])), 5
                ),
                "empirical_sigma_hat": round(
                    float(np.mean([s["empirical_reward_sigma_hat"] for s in seed_summaries])), 5
                ),
            }
        )

    csv_path = out_dir / "outer_rl_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path = out_dir / "outer_rl_report.json"
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(
            {
                "experiment_id": raw["experiment_id"],
                "elapsed_seconds": round(time.time() - t0, 2),
                "summary": summary_rows,
            },
            jf,
            indent=2,
            allow_nan=False,
        )

    fig_path = _plot_regret_and_lyapunov(mean_regret_curves, mean_lyap_curves, out_dir)
    print(f"[OUTER-RL DONE] Summary: {csv_path} | Figure: {fig_path} ({time.time() - t0:.2f}s)")
    for row in summary_rows:
        print(
            f"  {row['algorithm']:<22} | Reward={row['mean_reward']:.4f} | Cost={row['mean_cost']:.4f} "
            f"| Regret={row['mean_final_regret']:7.2f} ({row['early_regret_rate']:.4f}->{row['late_regret_rate']:.4f}) "
            f"| V: {row['initial_lyapunov_v']:.4f}->{row['final_lyapunov_v']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
