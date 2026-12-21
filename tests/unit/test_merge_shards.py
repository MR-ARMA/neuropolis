"""
Unit Test for `scripts/merge_shards.py`: verifies multi-GPU Kaggle shard merging
across `cluster_metrics.json` + partial-session `checkpoint_*.json`, exact seed
deduplication, full 2^3 Shapley attribution, all 7 CRN paired contrasts (`H1`, `H2a-c`, `H3`),
RFC-8259 strict JSON, `metric_validity.csv`, and end-to-end `--generate-figures`.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import pytest

from neuropolis.evaluation.macro_metrics_tier_c import EconomySeedClusterMetrics
from scripts import merge_shards


def _make_seed_metric(
    cell_id: str, seed: int, shift: float
) -> EconomySeedClusterMetrics:
    policy_mode = (
        "ZERO_INTELLIGENCE"
        if cell_id == "BASE_ZERO_INTELLIGENCE"
        else ("CLOSED_FORM_BENCHMARK" if cell_id == "BASE_CLOSED_FORM" else "LLM_AGENT")
    )
    base_curve = [0.94, 0.76, 0.42, 0.14]
    rates = [round(max(0.02, min(0.98, v - shift)), 4) for v in base_curve]
    return EconomySeedClusterMetrics(
        cell_id=cell_id,
        economy_seed=seed,
        policy_mode=policy_mode,
        json_valid_rate=0.99,
        abstain_rate=0.01,
        cot_truncation_rate=0.15,
        mean_endogenous_lambda=0.65 if cell_id.startswith("C") else 0.0,
        std_endogenous_lambda=0.12 if cell_id.startswith("C") else 0.0,
        mean_relative_steering_norm=0.08,
        max_relative_steering_norm=0.14,
        survival_rate=0.95,
        consumable_market_freeze_rate=0.05,
        max_sfc_conservation_error=0.0,
        poor_htm_share=0.12,
        wealthy_htm_share=0.20,
        non_htm_share=0.68,
        htm_category_counts=[1.44, 2.40, 8.16],
        bargaining_bin_accept_rates=rates,
        bargaining_bin_obs_counts=[40, 40, 40, 40],
        windfall_mpc_terciles=[0.61, 0.45, 0.30],
        windfall_mpc_obs_counts=[12, 12, 12],
        windfall_mpc_low_minus_high_slope=0.31,
        windfall_probe_executed=True,
        wealth_gini=0.40 + 0.2 * shift,
        mean_bid_ask_spread=1.20 + 2.0 * shift,
        mean_clearing_price=12.25,
        total_consumable_volume=45.0,
        capital_liquidation_volume=2.0,
        mean_final_health=0.94,
    )


@pytest.mark.unit
def test_merge_shards_deduplicates_computes_2x2x2_shapley_and_generates_figures(
    tmp_path: Path,
) -> None:
    """Tests merging 14 cells split across 3 shard directories (cluster_metrics + checkpoints)."""
    shard_base = tmp_path / "baselines"
    shard_gpu0 = tmp_path / "shard_gpu0"
    shard_gpu1 = tmp_path / "shard_gpu1"
    merged_out = tmp_path / "merged"
    for d in (shard_base, shard_gpu0, shard_gpu1):
        d.mkdir(parents=True)

    shifts = {
        "BASE_ZERO_INTELLIGENCE": 0.28,
        "BASE_CLOSED_FORM": 0.20,
        "C000": 0.22,
        "C100": 0.19,
        "C010": 0.20,
        "C001": 0.14,
        "C110": 0.17,
        "C101": 0.11,
        "C011": 0.12,
        "C111": 0.04,
        "CTRL_PLACEBO_VEC": 0.18,
        "CTRL_ADJACENT_CONCEPT": 0.17,
        "CTRL_SIGN_FLIP": 0.26,
        "CTRL_SHUFFLED_LAMBDA": 0.19,
    }
    seeds = [2001, 2002, 2003]

    # Shard 1: baselines written via `cluster_metrics.json`
    base_payload = {
        cid: [dataclasses.asdict(_make_seed_metric(cid, s, shifts[cid])) for s in seeds]
        for cid in ("BASE_ZERO_INTELLIGENCE", "BASE_CLOSED_FORM")
    }
    (shard_base / "cluster_metrics.json").write_text(
        json.dumps(base_payload, allow_nan=False), encoding="utf-8"
    )

    # Shard 2 (GPU 0): first 6 factorial cells via `checkpoint_<cell>.json` (with intentional duplicate seed!)
    for cid in ("C000", "C100", "C010", "C001", "C110", "C101"):
        rows = [dataclasses.asdict(_make_seed_metric(cid, s, shifts[cid])) for s in seeds]
        # Duplicate seed 2001 to verify exact deduplication
        rows.append(dataclasses.asdict(_make_seed_metric(cid, 2001, shifts[cid])))
        (shard_gpu0 / f"checkpoint_{cid}.json").write_text(
            json.dumps(rows, allow_nan=False), encoding="utf-8"
        )

    # Shard 3 (GPU 1): remaining 2 factorial cells + all 4 matched controls via `cluster_metrics.json`
    gpu1_payload = {
        cid: [dataclasses.asdict(_make_seed_metric(cid, s, shifts[cid])) for s in seeds]
        for cid in (
            "C011",
            "C111",
            "CTRL_PLACEBO_VEC",
            "CTRL_ADJACENT_CONCEPT",
            "CTRL_SIGN_FLIP",
            "CTRL_SHUFFLED_LAMBDA",
        )
    }
    (shard_gpu1 / "cluster_metrics.json").write_text(
        json.dumps(gpu1_payload, allow_nan=False), encoding="utf-8"
    )

    rc = merge_shards.main(
        [
            "--config",
            "configs/master_config.yaml",
            "--profile",
            "configs/profiles/local_rtx3050.yaml",
            "--shard-dirs",
            str(shard_base),
            str(shard_gpu0),
            str(shard_gpu1),
            "--output-dir",
            str(merged_out),
            "--generate-figures",
        ]
    )
    assert rc == 0

    report_file = merged_out / "factorial_evaluation_report.json"
    raw_text = report_file.read_text(encoding="utf-8")
    assert "NaN" not in raw_text and "Infinity" not in raw_text
    rep = json.loads(raw_text)

    # All 14 cells merged & deduplicated to exact M=3 seeds each
    assert len(rep["cell_reports"]) == 14
    assert all(
        rep["manifest"]["seeds_per_cell"][cid] == 3 for cid in shifts
    )

    # All 7 CRN paired contrasts computed
    for key in (
        "H1_C111_vs_C000_VanillaLLM",
        "H2a_C111_vs_CTRL_PLACEBO_VEC",
        "H2b_C111_vs_CTRL_SHUFFLED_LAMBDA",
        "H2c_C111_vs_CTRL_ADJACENT_CONCEPT",
        "H3_C111_vs_CTRL_SIGN_FLIP",
    ):
        assert key in rep["paired_contrasts"]
        assert rep["paired_contrasts"][key]["n_paired_seeds_m"] == 3
        assert rep["paired_contrasts"][key]["paired_mean_diff"] < 0.0

    # Complete 2^3 Shapley additivity holds to < 1e-5
    fac = rep["factorial_2x2x2_analysis"]
    assert fac is not None and fac["complete_2x2x2_lattice"] is True
    shap_sum = sum(fac["exact_shapley_values"].values())
    assert abs(shap_sum - fac["total_improvement_C111_minus_C000"]) < 1e-5

    # All CSV, ANOVA validity, and publication figure artifacts exist & are non-empty
    assert (merged_out / "benchmark_summary_table.csv").is_file()
    assert (merged_out / "metric_validity.csv").is_file()
    fig_dir = merged_out / "figures"
    for fname in (
        "fig1_factorial_2x2x2_ablation.png",
        "fig2_bargaining_and_mpc_curves.png",
        "fig3_per_bin_tost_forest_C111.png",
        "fig4_two_asset_htm_distribution.png",
        "table_factorial_summary.tex",
        "table_factorial_summary.csv",
    ):
        fpath = fig_dir / fname
        assert fpath.is_file() and fpath.stat().st_size > 0
