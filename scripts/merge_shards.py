"""
Multi-Shard Confirmatory Merger & Unified Report Builder (`scripts/merge_shards.py`).

Combines independent GPU/CPU shard directories (e.g., `baselines/`, `shard_gpu0/`,
`shard_gpu1/`, or resumed Kaggle sessions) from `cluster_metrics.json` and/or
`checkpoint_<cell_id>.json` files into a single unified evaluation package:
  - Exact `(cell_id, economy_seed)` deduplication and ascending seed ordering
  - Empirical `BASE_ZERO_INTELLIGENCE` null floors applied across all merged cells
  - Complete CRN paired cluster contrasts (`H1`, `H2a`, `H2b`, `H2c`, `H3`)
  - Complete 2^3 Yates factorial effects, interactions & exact Shapley attribution
  - Unified `metric_validity.csv` ANOVA matrix, `benchmark_summary_table.csv`,
    RFC-8259 strict `factorial_evaluation_report.json`, and optional `--generate-figures`
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from neuropolis.core.container import load_master_config
from neuropolis.evaluation.macro_metrics_tier_c import (
    EconomyMetricsCollector,
    EconomySeedClusterMetrics,
)
from neuropolis.evaluation.reporting import generate_all_publication_artifacts
from neuropolis.evaluation.stats_clustered_tost import (
    clustered_paired_contrast,
    compute_2x2x2_factorial_effects_and_shapley,
)
from neuropolis.evaluation.validity_anova import (
    evaluate_metric_validity_matrix,
    export_metric_validity_csv,
)
from neuropolis.models.pinning import EnvironmentPinning


def _coerce_cluster_metric(row: Dict[str, Any]) -> EconomySeedClusterMetrics:
    valid_fields = {f.name for f in dataclasses.fields(EconomySeedClusterMetrics)}
    filtered = {k: v for k, v in row.items() if k in valid_fields}
    return EconomySeedClusterMetrics(**filtered)


def load_and_deduplicate_shards(
    shard_dirs: Sequence[str | Path],
) -> Dict[str, List[EconomySeedClusterMetrics]]:
    """
    Loads both `cluster_metrics.json` and `checkpoint_*.json` across all `shard_dirs`,
    deduplicating strictly by `(cell_id, economy_seed)` and sorting seeds ascending.
    """
    merged_map: Dict[str, Dict[int, EconomySeedClusterMetrics]] = {}

    for raw_dir in shard_dirs:
        sdir = Path(raw_dir)
        if not sdir.is_dir():
            raise FileNotFoundError(f"Shard directory does not exist: '{sdir}'")

        cluster_file = sdir / "cluster_metrics.json"
        if cluster_file.is_file():
            with open(cluster_file, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            if isinstance(payload, dict):
                for cid, rows in payload.items():
                    if not isinstance(rows, list):
                        continue
                    bucket = merged_map.setdefault(str(cid), {})
                    for row in rows:
                        sc = _coerce_cluster_metric(row)
                        bucket[sc.economy_seed] = sc

        for ckpt_file in sorted(sdir.glob("checkpoint_*.json")):
            with open(ckpt_file, "r", encoding="utf-8") as fh:
                rows = json.load(fh)
            if not isinstance(rows, list):
                continue
            for row in rows:
                sc = _coerce_cluster_metric(row)
                bucket = merged_map.setdefault(sc.cell_id, {})
                bucket[sc.economy_seed] = sc

    canonical_order = [
        "BASE_ZERO_INTELLIGENCE",
        "BASE_CLOSED_FORM",
        "C000", "C100", "C010", "C001", "C110", "C101", "C011", "C111",
        "CTRL_PLACEBO_VEC",
        "CTRL_ADJACENT_CONCEPT",
        "CTRL_SIGN_FLIP",
        "CTRL_SHUFFLED_LAMBDA",
    ]
    ordered_keys = [k for k in canonical_order if k in merged_map] + sorted(
        k for k in merged_map if k not in canonical_order
    )
    return {
        cid: [merged_map[cid][s] for s in sorted(merged_map[cid].keys())]
        for cid in ordered_keys
        if merged_map[cid]
    }


def _export_merged_benchmark_csv(
    cell_reports: Dict[str, Dict[str, Any]], output_dir: str
) -> str:
    csv_path = os.path.join(output_dir, "benchmark_summary_table.csv")
    fieldnames = [
        "cell_id",
        "n_economy_seeds_m",
        "json_valid_rate",
        "survival_rate",
        "market_freeze_rate",
        "wealth_gini",
        "mean_bid_ask_spread",
        "mean_clearing_price",
        "mean_capital_liquidation_volume",
        "poor_htm_share",
        "wealthy_htm_share",
        "non_htm_share",
        "htm_debiased_jsd",
        "bargaining_debiased_w1",
        "bargaining_w1_ci95_lo",
        "bargaining_w1_ci95_hi",
        "bargaining_tost_equiv_bins",
        "htm_tost_equiv_bins",
        "windfall_mpc_slope",
        "mpc_tost_equiv_bins",
        "mean_endogenous_lambda",
        "max_sfc_conservation_error",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for cid, rep in cell_reports.items():
            htm_map = {
                b["bin_label"]: b["sim_cluster_mean"]
                for b in rep.get("htm_per_bin_tost", [])
            }
            w1 = rep["bargaining_w1"]
            writer.writerow(
                {
                    "cell_id": cid,
                    "n_economy_seeds_m": rep["n_economy_seeds_m"],
                    "json_valid_rate": rep["json_valid_rate"],
                    "survival_rate": rep["survival_rate"],
                    "market_freeze_rate": rep["market_freeze_rate"],
                    "wealth_gini": rep.get("wealth_gini", 0.0),
                    "mean_bid_ask_spread": rep.get("mean_bid_ask_spread", 0.0),
                    "mean_clearing_price": rep.get("mean_clearing_price", 12.0),
                    "mean_capital_liquidation_volume": rep.get(
                        "mean_capital_liquidation_volume", 0.0
                    ),
                    "poor_htm_share": htm_map.get("Poor_HtM", 0.0),
                    "wealthy_htm_share": htm_map.get("Wealthy_HtM", 0.0),
                    "non_htm_share": htm_map.get("Non_HtM", 0.0),
                    "htm_debiased_jsd": rep["htm_debiased_jsd"]["debiased_jsd"],
                    "bargaining_debiased_w1": w1["debiased_w1"],
                    "bargaining_w1_ci95_lo": w1["ci_95"][0],
                    "bargaining_w1_ci95_hi": w1["ci_95"][1],
                    "bargaining_tost_equiv_bins": sum(
                        1
                        for b in rep["bargaining_per_bin_tost"]
                        if b["statistically_equivalent"]
                    ),
                    "htm_tost_equiv_bins": sum(
                        1
                        for b in rep["htm_per_bin_tost"]
                        if b["statistically_equivalent"]
                    ),
                    "windfall_mpc_slope": (
                        rep["windfall_mpc_slope"]
                        if rep.get("windfall_mpc_slope") is not None
                        else ""
                    ),
                    "mpc_tost_equiv_bins": sum(
                        1
                        for b in rep.get("windfall_mpc_per_bin_tost", [])
                        if b["statistically_equivalent"]
                    ),
                    "mean_endogenous_lambda": rep["mean_endogenous_lambda"],
                    "max_sfc_conservation_error": rep["max_sfc_conservation_error"],
                }
            )
    return csv_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Neuropolis v3 Multi-Shard Merger, 2^3 Shapley Analyzer & Report Builder"
    )
    parser.add_argument("--config", type=str, default="configs/master_config.yaml")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument(
        "--shard-dirs",
        nargs="+",
        required=True,
        help="One or more shard output directories containing cluster_metrics.json or checkpoint_*.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/confirmatory_merged",
    )
    parser.add_argument(
        "--target-tost-cell",
        type=str,
        default="C111",
    )
    parser.add_argument(
        "--generate-figures",
        action="store_true",
        help="Automatically generate all 300-DPI PNG/PDF figures, LaTeX & CSV tables.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.time()
    args = parse_args(argv)
    base_cfg = load_master_config(args.config, profile_config_path=args.profile)

    clusters_by_cell = load_and_deduplicate_shards(args.shard_dirs)
    if not clusters_by_cell:
        print("[ERROR] No cluster metrics or checkpoints found across provided shard directories.")
        return 1

    os.makedirs(args.output_dir, exist_ok=True)
    min_conf_m = base_cfg.evaluation.stats.confirmatory_min_seeds_m

    zi_barg_floor: Optional[float] = None
    zi_mpc_floor: Optional[float] = None
    if "BASE_ZERO_INTELLIGENCE" in clusters_by_cell:
        zi_rep = EconomyMetricsCollector.aggregate_cell_clusters(
            cell_id="BASE_ZERO_INTELLIGENCE",
            seed_clusters=clusters_by_cell["BASE_ZERO_INTELLIGENCE"],
            config=base_cfg,
        )
        zi_barg_floor = float(zi_rep["bargaining_w1"]["debiased_w1"])
        if zi_rep["windfall_mpc_w1"] is not None:
            zi_mpc_floor = float(zi_rep["windfall_mpc_w1"]["debiased_w1"])

    cell_reports: Dict[str, Dict[str, Any]] = {}
    for cid, sc_list in clusters_by_cell.items():
        cell_reports[cid] = EconomyMetricsCollector.aggregate_cell_clusters(
            cell_id=cid,
            seed_clusters=sc_list,
            config=base_cfg,
            zi_bargaining_floor_w1=zi_barg_floor,
            zi_mpc_floor_w1=zi_mpc_floor,
        )

    paired_contrasts: Dict[str, Any] = {}
    for label, cell_a, cell_b in (
        ("H1_C111_vs_C000_VanillaLLM", "C111", "C000"),
        ("H2a_C111_vs_CTRL_PLACEBO_VEC", "C111", "CTRL_PLACEBO_VEC"),
        ("H2b_C111_vs_CTRL_SHUFFLED_LAMBDA", "C111", "CTRL_SHUFFLED_LAMBDA"),
        ("H2c_C111_vs_CTRL_ADJACENT_CONCEPT", "C111", "CTRL_ADJACENT_CONCEPT"),
        ("H3_C111_vs_CTRL_SIGN_FLIP", "C111", "CTRL_SIGN_FLIP"),
        ("C111_vs_BASE_ZERO_INTELLIGENCE", "C111", "BASE_ZERO_INTELLIGENCE"),
        (
            "BASE_CLOSED_FORM_vs_BASE_ZERO_INTELLIGENCE",
            "BASE_CLOSED_FORM",
            "BASE_ZERO_INTELLIGENCE",
        ),
        # Neuropolis v3.2.1 Surgical Tier-B Contrasts
        ("ACTION_REJECT_vs_C000", "C111_ACTION_REJECT", "C000"),
        ("ACTION_REJECT_vs_APPRAISAL", "C111_ACTION_REJECT", "C111_APPRAISAL"),
        ("ACTION_REJECT_vs_PLACEBO", "C111_ACTION_REJECT", "CTRL_PLACEBO"),
        ("ACTION_REJECT_vs_SIGN_FLIP", "C111_ACTION_REJECT", "CTRL_SIGN_FLIP"),
        ("ACTION_ORTH_vs_PLACEBO", "C111_ACTION_ORTH", "CTRL_PLACEBO"),
        ("DYNAMIC_PASTA_vs_C000", "C111_DYNAMIC_PASTA", "C000"),
        ("ACTION_PLUS_PASTA_vs_C000", "C111_ACTION_PLUS_PASTA", "C000"),
        ("OUTER_RL_vs_C000", "C111_OUTER_RL", "C000"),
        # --- این ۳ خط جدید ---
        ("DYNAMIC_PASTA_vs_PLACEBO", "C111_DYNAMIC_PASTA", "CTRL_PLACEBO"),
        ("ACTION_PLUS_PASTA_vs_PLACEBO", "C111_ACTION_PLUS_PASTA", "CTRL_PLACEBO"),
        ("OUTER_RL_vs_PLACEBO", "C111_OUTER_RL", "CTRL_PLACEBO"),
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
                    bits_map[(a, b, c)] = -float(
                        cell_reports[cid]["bargaining_w1"]["debiased_w1"]
                    )
    factorial_analysis = (
        compute_2x2x2_factorial_effects_and_shapley(bits_map)
        if len(bits_map) == 8
        else None
    )

    metrics_by_policy: Dict[str, Dict[str, Sequence[float]]] = {}
    for cid, sc_list in clusters_by_cell.items():
        metrics_by_policy[cid] = {
            "wealth_gini": [sc.wealth_gini for sc in sc_list],
            "mean_bid_ask_spread": [sc.mean_bid_ask_spread for sc in sc_list],
            "wealthy_htm_share": [sc.wealthy_htm_share for sc in sc_list],
            "market_freeze_rate": [sc.consumable_market_freeze_rate for sc in sc_list],
            "survival_rate": [sc.survival_rate for sc in sc_list],
            "sfc_conservation_error": [sc.max_sfc_conservation_error for sc in sc_list],
        }
    validity_rows = evaluate_metric_validity_matrix(metrics_by_policy)
    validity_csv = export_metric_validity_csv(
        validity_rows, os.path.join(args.output_dir, "metric_validity.csv")
    )

    min_completed_m = min(len(sc_list) for sc_list in clusters_by_cell.values())
    results_status = (
        "CONFIRMATORY_EXECUTED"
        if min_completed_m >= min_conf_m
        else "EXPLORATORY_OR_PARTIAL"
    )
    manifest: Dict[str, Any] = {
        "results_status": results_status,
        "experiment_id": base_cfg.experiment_id,
        "profile_name": base_cfg.profile_name,
        "git_commit_sha": EnvironmentPinning.resolve_git_sha(),
        "config_sha256": EnvironmentPinning.hash_config(base_cfg),
        "merged_shard_dirs": [str(Path(d)) for d in args.shard_dirs],
        "merged_cells": list(clusters_by_cell.keys()),
        "seeds_per_cell": {cid: len(sc_list) for cid, sc_list in clusters_by_cell.items()},
        "n_economy_seeds_completed_min": min_completed_m,
        "complete_2x2x2_lattice": bool(
            factorial_analysis is not None
            and factorial_analysis.get("complete_2x2x2_lattice", False)
        ),
        "merge_elapsed_seconds": round(time.time() - t0, 2),
    }

    with open(os.path.join(args.output_dir, "manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2, allow_nan=False)

    with open(os.path.join(args.output_dir, "cluster_metrics.json"), "w", encoding="utf-8") as cf:
        json.dump(
            {
                cid: [dataclasses.asdict(sc) for sc in sc_list]
                for cid, sc_list in clusters_by_cell.items()
            },
            cf,
            indent=2,
            allow_nan=False,
        )

    full_report = {
        "manifest": manifest,
        "cell_reports": cell_reports,
        "paired_contrasts": paired_contrasts,
        "factorial_2x2x2_analysis": factorial_analysis,
        "metric_validity": [dataclasses.asdict(r) for r in validity_rows],
    }
    report_path = os.path.join(args.output_dir, "factorial_evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as rf:
        json.dump(full_report, rf, indent=2, allow_nan=False)

    csv_path = _export_merged_benchmark_csv(cell_reports, args.output_dir)

    print(
        f"[MERGED] {len(clusters_by_cell)} cells (min M={min_completed_m}, status={results_status}) "
        f"-> {report_path}",
        flush=True,
    )
    print(f"[SAVED]  CSV:      {csv_path}")
    print(f"[SAVED]  Validity: {validity_csv}", flush=True)

    if args.generate_figures:
        fig_dir = os.path.join(args.output_dir, "figures")
        fig_paths = generate_all_publication_artifacts(
            full_report,
            fig_dir,
            target_tost_cell=args.target_tost_cell,
            is_synthetic=False,
        )
        print("[REPORTING] Generated merged publication artifacts:")
        for fp in fig_paths:
            print(f"  - {fp}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
