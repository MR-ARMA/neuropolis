"""
Tier-B Controlled 4-Bin CDA Bargaining Acceptance Runner (`scripts/run_tier_b_bargaining.py`).

Executes ALL 14 experimental arms (`BASE_ZERO_INTELLIGENCE`, `BASE_CLOSED_FORM`,
`C000`–`C111`, `CTRL_PLACEBO_VEC`, `CTRL_ADJACENT_CONCEPT`, `CTRL_SIGN_FLIP`,
`CTRL_SHUFFLED_LAMBDA`) across `M = 30` paired CRN seeds (`n = 120` per bin across all
4 Oosterbeek bins — ZERO missing bins!), outputting `factorial_evaluation_report.json`,
`cluster_metrics.json`, `benchmark_summary_table.csv`, `lambda_gradient_by_bin.json`,
and optional publication figures (`--generate-figures`).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch

from neuropolis.attention_steering.repe import DisjointRepEArtifacts
from neuropolis.core.container import apply_factorial_cell, load_master_config
from neuropolis.core.contracts import PolicyMode, RepEMode, TwoStageRepEConfig
from neuropolis.evaluation.human_protocols_tier_b import TierBBargainingBenchmark
from neuropolis.evaluation.macro_metrics_tier_c import (
    EconomyMetricsCollector,
    EconomySeedClusterMetrics,
)
from neuropolis.evaluation.reporting import generate_all_publication_artifacts
from neuropolis.evaluation.stats_clustered_tost import (
    clustered_paired_contrast,
    compute_2x2x2_factorial_effects_and_shapley,
)
from neuropolis.models.capability_gate import BackendCapabilityGate
from neuropolis.models.loader_whitebox import WhiteBoxModelBackend
from neuropolis.models.pinning import EnvironmentPinning
from scripts.merge_shards import _export_merged_benchmark_csv
from scripts.run_experiment import (
    _load_checkpoint_safely,
    build_full_factorial_and_control_specs,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Neuropolis v3.1 Tier-B Controlled 4-Bin CDA Bargaining Suite (B1)"
    )
    parser.add_argument("--config", type=str, default="configs/master_config.yaml")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--cells", type=str, default="ALL")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--allow-dev-seeds", action="store_true")
    parser.add_argument("--trials-per-bin", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--gamma-override",
        type=float,
        default=None,
        help="Optional explicit steering_strength_gamma override (e.g. calibrated gamma* from Gate 2).",
    )
    parser.add_argument("--output-dir", type=str, default="results/tier_b_bargaining")
    parser.add_argument("--generate-figures", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    t_start = time.time()
    args = parse_args(argv)
    base_cfg = load_master_config(args.config, profile_config_path=args.profile)

    if args.gamma_override is not None:
        for ps in base_cfg.attention_steering.plugins:
            if ps.plugin in ("repe", "controls"):
                ps.params["steering_strength_gamma"] = float(args.gamma_override)

    min_conf_m = base_cfg.evaluation.stats.confirmatory_min_seeds_m
    if args.seeds < min_conf_m and not args.allow_dev_seeds:
        raise ValueError(
            f"Confirmatory Tier-B inference requires --seeds >= {min_conf_m} (got {args.seeds}). "
            "Pass --allow-dev-seeds explicitly for smaller dev budgets."
        )

    all_specs = build_full_factorial_and_control_specs()
    cells_arg = args.cells.strip().upper()
    if cells_arg == "ALL":
        selected_ids = [
            "BASE_ZERO_INTELLIGENCE",
            "BASE_CLOSED_FORM",
            "C000", "C100", "C010", "C001", "C110", "C101", "C011", "C111",
            "CTRL_PLACEBO_VEC",
            "CTRL_ADJACENT_CONCEPT",
            "CTRL_SIGN_FLIP",
            "CTRL_SHUFFLED_LAMBDA",
        ]
    elif cells_arg == "FACTORIAL_8":
        selected_ids = ["C000", "C100", "C010", "C001", "C110", "C101", "C011", "C111"]
    elif cells_arg == "BASELINES":
        selected_ids = ["BASE_ZERO_INTELLIGENCE", "BASE_CLOSED_FORM"]
    else:
        alias_map = {
            "BASELINES": ["BASE_ZERO_INTELLIGENCE", "BASE_CLOSED_FORM"],
            "FACTORIAL_8": ["C000", "C100", "C010", "C001", "C110", "C101", "C011", "C111"],
        }
        selected_ids = []
        for raw_tok in (c.strip() for c in args.cells.split(",") if c.strip()):
            expanded = alias_map.get(raw_tok.upper(), [raw_tok])
            for cid in expanded:
                if cid not in all_specs:
                    raise ValueError(f"Unknown cell_id '{cid}'.")
                if cid not in selected_ids:
                    selected_ids.append(cid)

    seed_list = [base_cfg.master_seed + m for m in range(args.seeds)]
    os.makedirs(args.output_dir, exist_ok=True)

    needs_llm = any(
        all_specs[cid].policy_mode == PolicyMode.LLM_AGENT for cid in selected_ids
    )
    needs_arts = any(
        all_specs[cid].endogenous_repe and all_specs[cid].repe_mode != RepEMode.OFF
        for cid in selected_ids
    )

    verdict = BackendCapabilityGate.evaluate(base_cfg.models.params, steering_plugins=[])
    shared_backend: Optional[WhiteBoxModelBackend] = None
    shared_artifacts: Optional[DisjointRepEArtifacts] = None

    if needs_llm:
        shared_backend = WhiteBoxModelBackend(config=base_cfg.models.params)
        print(
            f"[TIER-B BOOT] Loading '{base_cfg.models.params.model_id}' "
            f"(dtype={verdict.resolved_compute_dtype}, attn={verdict.resolved_attn_impl})...",
            flush=True,
        )
        shared_backend.load(verdict)
        if needs_arts:
            model, _ = shared_backend.get_model_and_tokenizer()
            assert model is not None
            h_size = int(getattr(model.config, "hidden_size", 2048))
            repe_params: Dict[str, Any] = {}
            for ps in base_cfg.attention_steering.plugins:
                if ps.plugin in ("repe", "controls"):
                    repe_params = dict(ps.params)
                    break
            repe_cfg = TwoStageRepEConfig(**repe_params) if repe_params else TwoStageRepEConfig()
            shared_artifacts = DisjointRepEArtifacts.load_from_pt(
                repe_cfg.probe_artifact_path,
                expected_model_id=base_cfg.models.params.model_id,
                expected_hidden_size=h_size,
            )

    clusters_by_cell: Dict[str, List[EconomySeedClusterMetrics]] = {}
    lambda_grad_by_cell: Dict[str, List[float]] = {}

    for cid in selected_ids:
        cell_cfg = apply_factorial_cell(base_cfg, all_specs[cid])
        ckpt_path = os.path.join(args.output_dir, f"checkpoint_{cid}.json")
        cached = _load_checkpoint_safely(ckpt_path)

        print(
            f"\n[TIER-B EXEC] Cell {cid:<24} | Policy={cell_cfg.policy_mode.value} | "
            f"Delib={cell_cfg.deliberation.plugin} | MemFric={cell_cfg.memory.params.enabled} | "
            f"RepE={cell_cfg.factorial_cell.repe_mode.value} | M={len(seed_list)}",
            flush=True,
        )
        seed_results: List[EconomySeedClusterMetrics] = []
        cell_lam_grads: List[List[float]] = []

        for s_idx, s_val in enumerate(seed_list, start=1):
            if s_val in cached:
                seed_results.append(cached[s_val])
                continue
            t_s = time.time()
            sc, diag = TierBBargainingBenchmark.run_seed(
                cell_cfg,
                economy_seed=s_val,
                model_backend=shared_backend,
                artifacts=shared_artifacts,
                trials_per_bin=int(args.trials_per_bin),
                batch_size=int(args.batch_size),
            )
            seed_results.append(sc)
            cached[s_val] = sc
            cell_lam_grads.append(diag["mean_lambda_by_bin"])

            with open(ckpt_path, "w", encoding="utf-8") as cf:
                json.dump(
                    [dataclasses.asdict(cached[k]) for k in sorted(cached.keys())],
                    cf,
                    indent=2,
                    allow_nan=False,
                )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if s_idx == 1 or s_idx % 5 == 0 or s_idx == len(seed_list):
                print(
                    f"              Seed {s_idx:02d}/{len(seed_list)} ({time.time() - t_s:4.1f}s) | "
                    f"Valid={sc.json_valid_rate:.0%} | Bins={sc.bargaining_bin_accept_rates} | "
                    f"Lam={diag['mean_lambda_by_bin']}",
                    flush=True,
                )

        clusters_by_cell[cid] = seed_results
        if cell_lam_grads:
            arr_lg = np.asarray(cell_lam_grads, dtype=np.float64)
            lambda_grad_by_cell[cid] = [round(float(x), 4) for x in np.mean(arr_lg, axis=0)]

    zi_floor: Optional[float] = None
    if "BASE_ZERO_INTELLIGENCE" in clusters_by_cell:
        zi_rep = EconomyMetricsCollector.aggregate_cell_clusters(
            "BASE_ZERO_INTELLIGENCE",
            clusters_by_cell["BASE_ZERO_INTELLIGENCE"],
            base_cfg,
        )
        zi_floor = float(zi_rep["bargaining_w1"]["debiased_w1"])

    cell_reports: Dict[str, Dict[str, Any]] = {}
    for cid, sc_list in clusters_by_cell.items():
        cell_reports[cid] = EconomyMetricsCollector.aggregate_cell_clusters(
            cid, sc_list, base_cfg, zi_bargaining_floor_w1=zi_floor
        )

    paired_contrasts: Dict[str, Any] = {}
    for label, cell_a, cell_b in (
        ("H1_C111_vs_C000_VanillaLLM", "C111", "C000"),
        ("H2a_C111_vs_CTRL_PLACEBO_VEC", "C111", "CTRL_PLACEBO_VEC"),
        ("H2b_C111_vs_CTRL_SHUFFLED_LAMBDA", "C111", "CTRL_SHUFFLED_LAMBDA"),
        ("H2c_C111_vs_CTRL_ADJACENT_CONCEPT", "C111", "CTRL_ADJACENT_CONCEPT"),
        ("H3_C111_vs_CTRL_SIGN_FLIP", "C111", "CTRL_SIGN_FLIP"),
        ("C111_vs_BASE_ZERO_INTELLIGENCE", "C111", "BASE_ZERO_INTELLIGENCE"),
        ("BASE_CLOSED_FORM_vs_BASE_ZERO_INTELLIGENCE", "BASE_CLOSED_FORM", "BASE_ZERO_INTELLIGENCE"),
    ):
        if cell_a in cell_reports and cell_b in cell_reports:
            paired_contrasts[label] = clustered_paired_contrast(
                cell_a_by_seed=cell_reports[cell_a]["seed_level_bargaining_w1"],
                cell_b_by_seed=cell_reports[cell_b]["seed_level_bargaining_w1"],
                n_resamples_b=base_cfg.evaluation.stats.bootstrap_resamples_b,
                min_required_m=min_conf_m,
                seed=base_cfg.master_seed,
            )

    bits_map: Dict[Tuple[int, int, int], float] = {}
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                cid = f"C{a}{b}{c}"
                if cid in cell_reports:
                    bits_map[(a, b, c)] = -float(cell_reports[cid]["bargaining_w1"]["debiased_w1"])
    factorial_analysis = (
        compute_2x2x2_factorial_effects_and_shapley(bits_map)
        if len(bits_map) == 8
        else None
    )

    min_m = min(len(v) for v in clusters_by_cell.values())
    peak_vram = shared_backend.get_peak_vram_gib() if shared_backend is not None else 0.0
    manifest = EnvironmentPinning.build_runtime_manifest(
        base_cfg,
        verdict,
        results_status=("CONFIRMATORY_EXECUTED" if min_m >= min_conf_m else "EXPLORATORY_OR_DEV"),
        extra={
            "benchmark_protocol": "TierB_B1_Controlled_CDA_Bargaining",
            "selected_cells": list(clusters_by_cell.keys()),
            "trials_per_bin_per_seed": int(args.trials_per_bin),
            "gamma_override": args.gamma_override,
            "n_economy_seeds_completed_min": min_m,
            "peak_vram_gib": peak_vram,
            "wall_clock_seconds": round(time.time() - t_start, 2),
        },
    )

    with open(os.path.join(args.output_dir, "manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2, allow_nan=False)
    with open(os.path.join(args.output_dir, "cluster_metrics.json"), "w", encoding="utf-8") as cf:
        json.dump(
            {cid: [dataclasses.asdict(sc) for sc in sc_l] for cid, sc_l in clusters_by_cell.items()},
            cf,
            indent=2,
            allow_nan=False,
        )
    with open(
        os.path.join(args.output_dir, "lambda_gradient_by_bin.json"), "w", encoding="utf-8"
    ) as lf:
        json.dump(lambda_grad_by_cell, lf, indent=2, allow_nan=False)

    full_report = {
        "manifest": manifest,
        "cell_reports": cell_reports,
        "paired_contrasts": paired_contrasts,
        "factorial_2x2x2_analysis": factorial_analysis,
        "lambda_gradient_by_bin": lambda_grad_by_cell,
    }
    report_path = os.path.join(args.output_dir, "factorial_evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as rf:
        json.dump(full_report, rf, indent=2, allow_nan=False)

    csv_path = _export_merged_benchmark_csv(cell_reports, args.output_dir)
    print(f"\n[TIER-B SAVED] Report: {report_path}")
    print(f"[TIER-B SAVED] CSV:    {csv_path}")
    print(f"[TIER-B DONE]  PeakVRAM={peak_vram:.2f} GiB | Elapsed={time.time() - t_start:.1f}s", flush=True)

    if args.generate_figures:
        fig_dir = os.path.join(args.output_dir, "figures")
        generate_all_publication_artifacts(
            full_report, fig_dir, target_tost_cell="C111", is_synthetic=False
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
