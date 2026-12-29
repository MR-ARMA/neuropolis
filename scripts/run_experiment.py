"""
Master Confirmatory & Factorial Ablation Runner (`scripts/run_experiment.py`).

Executes complete 2^3 factorial arms (`C000`–`C111`), ALL 4 preregistered matched
controls (`CTRL_PLACEBO_VEC`, `CTRL_ADJACENT_CONCEPT`, `CTRL_SIGN_FLIP`,
`CTRL_SHUFFLED_LAMBDA` — closing `BUG-12`), and non-LLM baselines (`BASE_ZERO_INTELLIGENCE`,
`BASE_CLOSED_FORM`) under paired Common Random Numbers (`M >= 30` confirmatory seeds).

Outputs strict RFC-8259 JSON (`allow_nan=False`, closing `NEW-08`), `manifest.json`,
`cluster_metrics.json`, `factorial_evaluation_report.json`, `benchmark_summary_table.csv`,
and `metric_validity.csv`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import dataclasses
import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from neuropolis.attention_steering.composite import CompositeSteeringPipeline
from neuropolis.attention_steering.controls import RepEControlPlugin
from neuropolis.attention_steering.noop import NoOpSteeringPlugin
from neuropolis.attention_steering.repe import (
    DisjointRepEArtifacts,
    EndogenousRepEPlugin,
)
from neuropolis.core.container import apply_factorial_cell, load_master_config
from neuropolis.core.contracts import (
    FactorialCellSpec,
    MasterSimulationConfig,
    PolicyMode,
    RepEMode,
    TwoStageRepEConfig,
)
from neuropolis.core.engine import build_simulation_engine
from neuropolis.core.protocols import IModelBackend, ISteeringPlugin
from neuropolis.economics.game_master import TickMacroSummary
from neuropolis.evaluation.macro_metrics_tier_c import (
    EconomyMetricsCollector,
    EconomySeedClusterMetrics,
)
from neuropolis.evaluation.stats_clustered_tost import (
    clustered_paired_contrast,
    compute_2x2x2_factorial_effects_and_shapley,
)
from neuropolis.evaluation.telemetry_ringbuffer import TelemetryRingBufferWriter
from neuropolis.evaluation.validity_anova import (
    evaluate_metric_validity_matrix,
    export_metric_validity_csv,
)
from neuropolis.evaluation.windfall_mpc import (
    ActiveWindfallShadowState,
    ExogenousWindfallMPCProbe,
)
from neuropolis.models.capability_gate import BackendCapabilityGate
from neuropolis.models.loader_whitebox import WhiteBoxModelBackend
from neuropolis.models.pinning import EnvironmentPinning


def build_full_factorial_and_control_specs() -> Dict[str, FactorialCellSpec]:
    """Complete 2^3 factorial lattice + all 4 matched negative controls + 2 non-LLM baselines."""
    specs: Dict[str, FactorialCellSpec] = {}
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                cid = f"C{a}{b}{c}"
                specs[cid] = FactorialCellSpec(
                    cell_id=cid,
                    deliberation_bottleneck=bool(a),
                    memory_friction=bool(b),
                    endogenous_repe=bool(c),
                    repe_mode=(
                        RepEMode.ENDOGENOUS_PROBE_GATED if c == 1 else RepEMode.OFF
                    ),
                    policy_mode=PolicyMode.LLM_AGENT,
                )

    for cid, mode in (
        ("CTRL_PLACEBO_VEC", RepEMode.PLACEBO_RANDOM_VECTOR),
        ("CTRL_ADJACENT_CONCEPT", RepEMode.ADJACENT_CONCEPT),
        ("CTRL_SIGN_FLIP", RepEMode.SIGN_FLIP),
        ("CTRL_SHUFFLED_LAMBDA", RepEMode.SHUFFLED_LAMBDA),
    ):
        specs[cid] = FactorialCellSpec(
            cell_id=cid,
            deliberation_bottleneck=True,
            memory_friction=True,
            endogenous_repe=True,
            repe_mode=mode,
            policy_mode=PolicyMode.LLM_AGENT,
        )

    specs["BASE_ZERO_INTELLIGENCE"] = FactorialCellSpec(
        cell_id="BASE_ZERO_INTELLIGENCE",
        deliberation_bottleneck=False,
        memory_friction=False,
        endogenous_repe=False,
        repe_mode=RepEMode.OFF,
        policy_mode=PolicyMode.ZERO_INTELLIGENCE,
    )
    specs["BASE_CLOSED_FORM"] = FactorialCellSpec(
        cell_id="BASE_CLOSED_FORM",
        deliberation_bottleneck=False,
        memory_friction=False,
        endogenous_repe=False,
        repe_mode=RepEMode.OFF,
        policy_mode=PolicyMode.CLOSED_FORM_BENCHMARK,
    )
    return specs


def _build_steering_for_cell(
    cell_cfg: MasterSimulationConfig,
    artifacts: Optional[DisjointRepEArtifacts],
    economy_seed: int,
) -> ISteeringPlugin:
    if (
        cell_cfg.policy_mode != PolicyMode.LLM_AGENT
        or not cell_cfg.factorial_cell.endogenous_repe
        or cell_cfg.factorial_cell.repe_mode == RepEMode.OFF
    ):
        return NoOpSteeringPlugin()

    repe_params: Dict[str, Any] = {}
    for ps in cell_cfg.attention_steering.plugins:
        if ps.plugin in ("repe", "controls"):
            repe_params = dict(ps.params)
            break
    repe_params["enabled"] = True
    repe_params["mode"] = cell_cfg.factorial_cell.repe_mode.value
    repe_cfg = TwoStageRepEConfig(**repe_params)

    if cell_cfg.factorial_cell.repe_mode in (
        RepEMode.ENDOGENOUS_PROBE_GATED,
        RepEMode.ACTION_REJECT,
        RepEMode.ACTION_REJECT_ORTH,
        RepEMode.OUTER_POLICY_CONTROLLED,
    ):
        return EndogenousRepEPlugin(config=repe_cfg, artifacts=artifacts, seed=economy_seed)
    return RepEControlPlugin(config=repe_cfg, artifacts=artifacts, seed=economy_seed)



def execute_single_economy_seed(
    cell_cfg: MasterSimulationConfig,
    economy_seed: int,
    *,
    model_backend: Optional[IModelBackend] = None,
    shared_artifacts: Optional[DisjointRepEArtifacts] = None,
    eval_windfall_mpc: bool = True,
    windfall_horizon: int = 2,
    turn_log_dir: Optional[str] = None,
) -> EconomySeedClusterMetrics:
    cell_id = cell_cfg.factorial_cell.cell_id
    run_id = f"{cell_cfg.experiment_id}__{cell_id}__seed{economy_seed:03d}"

    telemetry_writer = (
        TelemetryRingBufferWriter(
            output_dir=turn_log_dir,
            run_prefix=f"{cell_id}_s{economy_seed:03d}",
            format="jsonl",
        )
        if turn_log_dir is not None
        else None
    )
    steering = _build_steering_for_cell(cell_cfg, shared_artifacts, economy_seed)
    engine = build_simulation_engine(
        cell_cfg,
        economy_seed=economy_seed,
        run_id=run_id,
        model_backend=model_backend,
        steering_pipeline=steering,
        telemetry_writer=telemetry_writer,
        retain_turn_records=True,
    )

    total_ticks = cell_cfg.burn_in_ticks + cell_cfg.active_ticks
    post_burn_in_summaries: List[TickMacroSummary] = []
    windfall_mpcs: Optional[List[Optional[float]]] = None
    windfall_counts: Optional[List[int]] = None
    active_shadow: Optional[ActiveWindfallShadowState] = None

    windfall_trigger_tick = cell_cfg.burn_in_ticks + max(
        1, min(4, max(1, cell_cfg.active_ticks - windfall_horizon))
    )

    try:
        for tick in range(1, total_ticks + 1):
            if eval_windfall_mpc and tick == windfall_trigger_tick:
                active_shadow = ExogenousWindfallMPCProbe.fork_treated_windfall_branch(
                    engine=engine,
                    start_tick=tick,
                    windfall_amount=cell_cfg.evaluation.windfall_amount,
                    horizon_ticks=windfall_horizon,
                )

            summary = engine.run_tick(tick)
            if tick > cell_cfg.burn_in_ticks:
                post_burn_in_summaries.append(summary)

            if active_shadow is not None:
                ExogenousWindfallMPCProbe.step_treated_and_record(
                    shadow=active_shadow,
                    tick=tick,
                    main_control_summary=summary,
                )
                if active_shadow.steps_completed >= active_shadow.horizon_ticks:
                    windfall_mpcs, windfall_counts = (
                        ExogenousWindfallMPCProbe.finalize_tercile_mpc(active_shadow)
                    )
                    active_shadow = None

        if active_shadow is not None:
            windfall_mpcs, windfall_counts = (
                ExogenousWindfallMPCProbe.finalize_tercile_mpc(active_shadow)
            )
            active_shadow = None

        engine.finalize()
        return EconomyMetricsCollector.summarize_single_economy_seed(
            config=cell_cfg,
            economy_seed=economy_seed,
            engine=engine,
            post_burn_in_summaries=post_burn_in_summaries,
            windfall_mpc_terciles=windfall_mpcs,
            windfall_mpc_counts=windfall_counts,
        )
    finally:
        engine.close()


def _parallel_non_llm_worker(
    args_tuple: Tuple[Dict[str, Any], int, bool, int, Optional[str]]
) -> EconomySeedClusterMetrics:
    raw_cfg, seed, eval_mpc, wf_h, log_dir = args_tuple
    cfg = MasterSimulationConfig(**raw_cfg)
    return execute_single_economy_seed(
        cell_cfg=cfg,
        economy_seed=seed,
        eval_windfall_mpc=eval_mpc,
        windfall_horizon=wf_h,
        turn_log_dir=log_dir,
    )


def _load_checkpoint_safely(ckpt_path: str) -> Dict[int, EconomySeedClusterMetrics]:
    cached: Dict[int, EconomySeedClusterMetrics] = {}
    if not os.path.exists(ckpt_path):
        return cached
    valid_fields = {f.name for f in dataclasses.fields(EconomySeedClusterMetrics)}
    with open(ckpt_path, "r", encoding="utf-8") as cf:
        for row in json.load(cf):
            filtered = {k: v for k, v in row.items() if k in valid_fields}
            sc_obj = EconomySeedClusterMetrics(**filtered)
            cached[sc_obj.economy_seed] = sc_obj
    return cached


def _export_benchmark_csv(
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
        description="Neuropolis v3: 2^3 Factorial Ablation & Multi-Seed Clustered Runner"
    )
    parser.add_argument("--config", type=str, default="configs/master_config.yaml")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--cells", type=str, default="BASELINES")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--allow-dev-seeds", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-windfall-mpc", action="store_true")
    parser.add_argument("--max-runtime-minutes", type=float, default=420.0)
    parser.add_argument("--save-turn-logs", action="store_true")
    parser.add_argument("--output-dir", type=str, default="results/neuropolis_v3")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    t_start = time.time()
    args = parse_args(argv)
    base_cfg = load_master_config(args.config, profile_config_path=args.profile)

    min_conf_m = base_cfg.evaluation.stats.confirmatory_min_seeds_m
    if args.seeds < min_conf_m and not args.allow_dev_seeds:
        raise ValueError(
            f"Confirmatory clustered inference requires --seeds >= {min_conf_m} (got {args.seeds}). "
            "Pass --allow-dev-seeds explicitly for smaller local/exploratory seed budgets."
        )

    all_specs = build_full_factorial_and_control_specs()
    alias_map: Dict[str, List[str]] = {
        "ALL": [
            "BASE_ZERO_INTELLIGENCE",
            "BASE_CLOSED_FORM",
            "C000", "C100", "C010", "C001", "C110", "C101", "C011", "C111",
            "CTRL_PLACEBO_VEC",
            "CTRL_ADJACENT_CONCEPT",
            "CTRL_SIGN_FLIP",
            "CTRL_SHUFFLED_LAMBDA",
        ],
        "FACTORIAL_8": ["C000", "C100", "C010", "C001", "C110", "C101", "C011", "C111"],
        "BASELINES": ["BASE_ZERO_INTELLIGENCE", "BASE_CLOSED_FORM"],
    }
    selected_cell_ids: List[str] = []
    for raw_tok in (c.strip() for c in args.cells.split(",") if c.strip()):
        expanded = alias_map.get(raw_tok.upper(), [raw_tok])
        for cid in expanded:
            if cid not in all_specs:
                raise ValueError(
                    f"Unknown cell_id '{cid}'. Valid options: {sorted(all_specs.keys())}"
                )
            if cid not in selected_cell_ids:
                selected_cell_ids.append(cid)



    seed_list = [base_cfg.master_seed + m for m in range(args.seeds)]
    os.makedirs(args.output_dir, exist_ok=True)
    turn_log_dir = os.path.join(args.output_dir, "turn_logs") if args.save_turn_logs else None

    needs_llm = any(
        all_specs[cid].policy_mode == PolicyMode.LLM_AGENT for cid in selected_cell_ids
    )
    needs_repe_artifacts = any(
        all_specs[cid].endogenous_repe and all_specs[cid].repe_mode != RepEMode.OFF
        for cid in selected_cell_ids
    )

    shared_backend: Optional[WhiteBoxModelBackend] = None
    shared_artifacts: Optional[DisjointRepEArtifacts] = None
    verdict = BackendCapabilityGate.evaluate(
        base_cfg.models.params,
        steering_plugins=[],
        shadow_attention_verification=base_cfg.attention_steering.shadow_attention_verification,
    )

    if needs_llm:
        shared_backend = WhiteBoxModelBackend(config=base_cfg.models.params)
        print(
            f"[BOOT] Loading '{base_cfg.models.params.model_id}' "
            f"(dtype={verdict.resolved_compute_dtype}, attn={verdict.resolved_attn_impl})...",
            flush=True,
        )
        shared_backend.load(verdict)
        if needs_repe_artifacts:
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

    max_runtime_sec = max(60.0, float(args.max_runtime_minutes) * 60.0)
    time_cap_reached = False
    eval_mpc = (not args.skip_windfall_mpc) and base_cfg.evaluation.windfall_enabled
    wf_horizon = base_cfg.evaluation.windfall_horizon
    clusters_by_cell: Dict[str, List[EconomySeedClusterMetrics]] = {}

    for cid in selected_cell_ids:
        cell_cfg = apply_factorial_cell(base_cfg, all_specs[cid])
        print(
            f"\n[EXEC] Cell {cid:<24} | Policy={cell_cfg.policy_mode.value} | "
            f"Delib={cell_cfg.deliberation.plugin} | RepE={cell_cfg.factorial_cell.repe_mode.value} | "
            f"M={len(seed_list)}",
            flush=True,
        )

        if cell_cfg.policy_mode != PolicyMode.LLM_AGENT and args.workers > 1 and len(seed_list) > 1:
            raw_json_cfg = cell_cfg.model_dump(mode="json")
            tasks = [
                (raw_json_cfg, s_val, eval_mpc, wf_horizon, turn_log_dir)
                for s_val in seed_list
            ]
            seed_results: List[EconomySeedClusterMetrics] = []
            with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
                futures = [pool.submit(_parallel_non_llm_worker, t_arg) for t_arg in tasks]
                for fut in as_completed(futures):
                    seed_results.append(fut.result())
            seed_results.sort(key=lambda r: r.economy_seed)
            clusters_by_cell[cid] = seed_results
        else:
            ckpt_path = os.path.join(args.output_dir, f"checkpoint_{cid}.json")
            cached_by_seed = _load_checkpoint_safely(ckpt_path)
            seed_results = []
            for s_idx, s_val in enumerate(seed_list, start=1):
                if s_val in cached_by_seed:
                    seed_results.append(cached_by_seed[s_val])
                    continue
                if (time.time() - t_start) >= max_runtime_sec:
                    time_cap_reached = True
                    break
                t_seed = time.time()
                res = execute_single_economy_seed(
                    cell_cfg=cell_cfg,
                    economy_seed=s_val,
                    model_backend=shared_backend,
                    shared_artifacts=shared_artifacts,
                    eval_windfall_mpc=eval_mpc,
                    windfall_horizon=wf_horizon,
                    turn_log_dir=turn_log_dir,
                )
                seed_results.append(res)
                cached_by_seed[s_val] = res
                with open(ckpt_path, "w", encoding="utf-8") as cf:
                    json.dump(
                        [
                            dataclasses.asdict(cached_by_seed[k])
                            for k in sorted(cached_by_seed.keys())
                        ],
                        cf,
                        indent=2,
                        allow_nan=False,
                    )
                print(
                    f"       Seed {s_idx:02d}/{len(seed_list)} (s={s_val}) in {time.time() - t_seed:5.1f}s "
                    f"| Valid={res.json_valid_rate:.0%} | Freeze={res.consumable_market_freeze_rate:.0%} "
                    f"| Gini={res.wealth_gini:.3f} | SFC={res.max_sfc_conservation_error:.1e}",
                    flush=True,
                )
            if seed_results:
                clusters_by_cell[cid] = seed_results
            if time_cap_reached:
                break

    if not clusters_by_cell:
        print("[WARN] No seeds completed before exit.")
        return 1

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

    # CRN Paired Contrasts across all preregistered hypotheses H1, H2, H3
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

    # Exact 2^3 Factorial Analysis & Shapley Attribution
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

    # Metric-Validity ANOVA Matrix (`metric_validity.csv`)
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
    peak_vram = shared_backend.get_peak_vram_gib() if shared_backend is not None else 0.0
    manifest = EnvironmentPinning.build_runtime_manifest(
        base_cfg,
        verdict,
        results_status=(
            "CONFIRMATORY_EXECUTED" if min_completed_m >= min_conf_m else "EXPLORATORY_OR_DEV"
        ),
        extra={
            "selected_cells": list(clusters_by_cell.keys()),
            "n_economy_seeds_target": args.seeds,
            "n_economy_seeds_completed_min": min_completed_m,
            "time_cap_triggered": time_cap_reached,
            "peak_vram_gib": peak_vram,
            "wall_clock_seconds": round(time.time() - t_start, 2),
        },
    )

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

    csv_path = _export_benchmark_csv(cell_reports, args.output_dir)
    print(f"\n[SAVED] Report:   {report_path}")
    print(f"[SAVED] CSV:      {csv_path}")
    print(f"[SAVED] Validity: {validity_csv}")
    print(f"[DONE]  PeakVRAM={peak_vram:.2f} GiB | Elapsed={time.time() - t_start:.2f}s", flush=True)
    return 0


__all__ = [
    "CompositeSteeringPipeline",
    "build_full_factorial_and_control_specs",
    "execute_single_economy_seed",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
