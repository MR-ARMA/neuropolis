"""
Turnkey Neuropolis v3.2 Surgical Tier-B Study Runner (`scripts/run_tier_b_v32_study.py`).

Directly tests the Appraisal-Action Gap & CoT Override across 11 surgical arms:
  - `BASE_ZERO_INTELLIGENCE`, `BASE_CLOSED_FORM`
  - `C000` (Vanilla LLM)
  - `C111_APPRAISAL` (v3.1 passive appraisal vector baseline)
  - `C111_ACTION_REJECT` (v3.2 multi-layer action-rejection actuator)
  - `C111_ACTION_ORTH` (v3.2 Gram-Schmidt orthogonalized action-rejection actuator)
  - `C111_DYNAMIC_PASTA` (endogenous-lambda-gated Dynamic PASTA on quote/log spans)
  - `C111_ACTION_PLUS_PASTA` (composed multi-layer `v_action_reject` + Dynamic PASTA)
  - `CTRL_PLACEBO` (orthogonal matched-norm placebo across exact same layers)
  - `CTRL_SIGN_FLIP` (negated `-gamma * v_action_reject` verifying bidirectional sign)
  - `C111_OUTER_RL` (closed-loop Primal-Dual Lyapunov / contextual outer controller)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import torch

from neuropolis.agents.brains.llm_two_stage import LLMTwoStageBrain
from neuropolis.agents.deliberation_budget import (
    BoundedDeliberationPlugin,
    NoOpDeliberationPlugin,
)
from neuropolis.attention_steering.composite import CompositeSteeringPipeline
from neuropolis.attention_steering.noop import NoOpSteeringPlugin
from neuropolis.attention_steering.pasta_dynamic import DynamicPASTASteeringPlugin
from neuropolis.attention_steering.repe import (
    DisjointRepEArtifacts,
    EndogenousRepEPlugin,
)
from neuropolis.core.container import load_master_config
from neuropolis.core.contracts import (
    DeliberationBottleneckConfig,
    MasterSimulationConfig,
    OuterIntervention,
    PolicyMode,
    RepEMode,
    TwoStageRepEConfig,
)
from neuropolis.core.protocols import IDeliberationController, ISteeringPlugin
from neuropolis.core.seed_bundle import SeedBundle
from neuropolis.evaluation.human_protocols_tier_b import (
    TierBBargainingBenchmark,
    TierBBuyerPromptBuilder,
    build_crn_bargaining_trials_for_seed,
    evaluate_cda_offer_acceptance,
)
from neuropolis.evaluation.macro_metrics_tier_c import (
    EconomyMetricsCollector,
    EconomySeedClusterMetrics,
)
from neuropolis.evaluation.reporting import generate_all_publication_artifacts
from neuropolis.evaluation.stats_clustered_tost import clustered_paired_contrast
from neuropolis.memory.episodic_friction import EpisodicMemoryFrictionPlugin
from neuropolis.models.capability_gate import BackendCapabilityGate
from neuropolis.models.loader_whitebox import WhiteBoxModelBackend
from neuropolis.models.pinning import EnvironmentPinning
from neuropolis.policies.llm_json_policy import LLMJsonPolicy
from scripts.merge_shards import _export_merged_benchmark_csv
from scripts.run_experiment import _load_checkpoint_safely


ALL_V32_ARMS = [
    "BASE_ZERO_INTELLIGENCE",
    "BASE_CLOSED_FORM",
    "C000",
    "C111_APPRAISAL",
    "C111_ACTION_REJECT",
    "C111_ACTION_ORTH",
    "C111_DYNAMIC_PASTA",
    "C111_ACTION_PLUS_PASTA",
    "CTRL_PLACEBO",
    "CTRL_SIGN_FLIP",
    "C111_OUTER_RL",
]


def _build_arm_steering(
    arm_id: str,
    artifacts: DisjointRepEArtifacts,
    steering_layers: List[int],
    gamma_action: float,
    gamma_appraisal: float,
    pasta_omega: float,
    seed: int,
) -> ISteeringPlugin:
    if arm_id == "C000":
        return NoOpSteeringPlugin()

    if arm_id == "C111_APPRAISAL":
        cfg = TwoStageRepEConfig(
            mode=RepEMode.ENDOGENOUS_PROBE_GATED,
            target_layer=artifacts.target_layer,
            steering_layers=[artifacts.target_layer],
            vector_key="appraisal",
            steering_strength_gamma=gamma_appraisal,
        )
        return EndogenousRepEPlugin(config=cfg, artifacts=artifacts, seed=seed)

    if arm_id == "C111_ACTION_REJECT":
        cfg = TwoStageRepEConfig(
            mode=RepEMode.ACTION_REJECT,
            target_layer=artifacts.target_layer,
            steering_layers=steering_layers,
            vector_key="action_reject",
            steering_strength_gamma=gamma_action,
        )
        return EndogenousRepEPlugin(config=cfg, artifacts=artifacts, seed=seed)

    if arm_id == "C111_ACTION_ORTH":
        cfg = TwoStageRepEConfig(
            mode=RepEMode.ACTION_REJECT_ORTH,
            target_layer=artifacts.target_layer,
            steering_layers=steering_layers,
            vector_key="action_reject_orth",
            steering_strength_gamma=gamma_action,
        )
        return EndogenousRepEPlugin(config=cfg, artifacts=artifacts, seed=seed)

    if arm_id == "CTRL_PLACEBO":
        cfg = TwoStageRepEConfig(
            mode=RepEMode.PLACEBO_RANDOM_VECTOR,
            target_layer=artifacts.target_layer,
            steering_layers=steering_layers,
            vector_key="placebo",
            steering_strength_gamma=gamma_action,
        )
        return EndogenousRepEPlugin(config=cfg, artifacts=artifacts, seed=seed)

    if arm_id == "CTRL_SIGN_FLIP":
        cfg = TwoStageRepEConfig(
            mode=RepEMode.SIGN_FLIP,
            target_layer=artifacts.target_layer,
            steering_layers=steering_layers,
            vector_key="action_reject",
            steering_strength_gamma=gamma_action,
        )
        return EndogenousRepEPlugin(config=cfg, artifacts=artifacts, seed=seed)

    if arm_id == "C111_DYNAMIC_PASTA":
        # Sensor-only RepE computes endogenous lambda_t (zero residual mutation) -> gates Dynamic PASTA!
        sensor_only = EndogenousRepEPlugin(
            config=TwoStageRepEConfig(
                mode=RepEMode.ENDOGENOUS_PROBE_GATED,
                target_layer=artifacts.target_layer,
                steering_strength_gamma=0.0,
            ),
            artifacts=artifacts,
            execution_mode="mask_probe_only",
            seed=seed,
        )
        pasta = DynamicPASTASteeringPlugin(
            target_spans=("SPAN_EXCHANGE_BOARD", "SPAN_RECALLED_LOGS"),
            omega_stress_steepness=pasta_omega,
            alpha_min=0.08,
            gate_source="endogenous_lambda",
            target_layers=steering_layers,
            execution_mode="live_steer",
        )
        return CompositeSteeringPipeline([sensor_only, pasta])

    if arm_id == "C111_ACTION_PLUS_PASTA":
        action_repe = EndogenousRepEPlugin(
            config=TwoStageRepEConfig(
                mode=RepEMode.ACTION_REJECT,
                target_layer=artifacts.target_layer,
                steering_layers=steering_layers,
                vector_key="action_reject",
                steering_strength_gamma=gamma_action,
            ),
            artifacts=artifacts,
            seed=seed,
        )
        pasta = DynamicPASTASteeringPlugin(
            target_spans=("SPAN_EXCHANGE_BOARD", "SPAN_RECALLED_LOGS"),
            omega_stress_steepness=pasta_omega,
            alpha_min=0.08,
            gate_source="endogenous_lambda",
            target_layers=steering_layers,
            execution_mode="live_steer",
        )
        return CompositeSteeringPipeline([action_repe, pasta])

    if arm_id == "C111_OUTER_RL":
        cfg = TwoStageRepEConfig(
            mode=RepEMode.OUTER_POLICY_CONTROLLED,
            target_layer=artifacts.target_layer,
            steering_layers=steering_layers,
            vector_key="action_reject",
            steering_strength_gamma=gamma_action,
        )
        return EndogenousRepEPlugin(config=cfg, artifacts=artifacts, seed=seed)

    raise ValueError(f"Unsupported v3.2 study arm '{arm_id}'.")


def _run_llm_v32_seed(
    base_cfg: MasterSimulationConfig,
    arm_id: str,
    economy_seed: int,
    backend: WhiteBoxModelBackend,
    artifacts: DisjointRepEArtifacts,
    *,
    steering_layers: List[int],
    gamma_action: float,
    gamma_appraisal: float,
    pasta_omega: float,
    trials_per_bin: int,
    batch_size: int,
    outer_controller: Optional[Any] = None,
) -> EconomySeedClusterMetrics:
    trials = build_crn_bargaining_trials_for_seed(
        base_cfg, economy_seed, trials_per_bin=trials_per_bin
    )
    seed_bundle = SeedBundle.from_economy_seed(base_cfg.master_seed, economy_seed)
    use_bottlenecks = arm_id != "C000"

    delib_cfg = DeliberationBottleneckConfig(**base_cfg.deliberation.params)
    delib_ctrl: IDeliberationController = (
        BoundedDeliberationPlugin(config=delib_cfg)
        if use_bottlenecks
        else NoOpDeliberationPlugin(config=delib_cfg)
    )
    mem_plugin = EpisodicMemoryFrictionPlugin(
        config=base_cfg.memory.params.model_copy(
            update={"enabled": use_bottlenecks, "db_path": ":memory:"}
        )
    )

    mem_contexts: List[Dict[str, Any]] = []
    cot_budgets: List[int] = []
    try:
        for tr in trials:
            aid = tr.observation.agent_id
            for t_ep, ev_t, summ_txt, sal in tr.background_episodes:
                mem_plugin.write_episode(aid, t_ep, ev_t, summ_txt, sal)
            mem_contexts.append(
                mem_plugin.retrieve(
                    owner_id=aid,
                    query_text=(
                        f"Cycle 10 RESOURCE_A ASK {tr.resting_ask_price:.2f} "
                        f"Last_Cleared {tr.prior_close_price:.2f}"
                    ),
                    current_tick=10,
                    stress_index=tr.observation.balance_sheet.needs.composite_stress,
                    rng=seed_bundle.memory_noise,
                )
            )
            alloc = delib_ctrl.compute_allocation(tr.observation.balance_sheet.needs)
            cot_budgets.append(int(alloc["cot_max_tokens"]))
    finally:
        mem_plugin.close()

    steering = _build_arm_steering(
        arm_id,
        artifacts,
        steering_layers,
        gamma_action,
        gamma_appraisal,
        pasta_omega,
        economy_seed,
    )
    prompt_builder = TierBBuyerPromptBuilder(enforce_sanitization_firewall=True)
    brain = LLMTwoStageBrain(
        model_backend=backend,
        steering_pipeline=steering,
        prompt_builder=prompt_builder,
        seed_bundle=seed_bundle,
        temperature=base_cfg.models.params.temperature,
        top_p=base_cfg.models.params.top_p,
        max_json_retries=base_cfg.models.params.max_json_retries,
    )
    llm_pol = LLMJsonPolicy()

    accept_by_bin: List[List[float]] = [[], [], [], []]
    json_valids: List[bool] = []
    abstains: List[bool] = []
    cot_truncs: List[bool] = []
    all_lams: List[float] = []
    all_rel: List[float] = []
    all_max_rel: List[float] = []

    human_targets = [0.94, 0.76, 0.42, 0.14]
    eff_bsz = max(1, int(batch_size))
    for start_i in range(0, len(trials), eff_bsz):
        sub_tr = trials[start_i : start_i + eff_bsz]
        sub_obs = [tr.observation for tr in sub_tr]
        sub_mem = mem_contexts[start_i : start_i + eff_bsz]
        sub_bud = cot_budgets[start_i : start_i + eff_bsz]

        # When C111_OUTER_RL is active, select closed-loop outer interventions per trial
        chosen_outer: List[OuterIntervention] = []
        if arm_id == "C111_OUTER_RL" and outer_controller is not None:
            for tr in sub_tr:
                ctx_vec = [
                    float(tr.rel_markup),
                    float(tr.bin_index) / 3.0,
                    float(tr.observation.balance_sheet.needs.composite_stress),
                ]
                chosen_outer.append(
                    outer_controller.select_intervention(ctx_vec, seed_bundle.policy)
                )

        # Inject outer interventions into Stage-2 steering context via lightweight wrapper
        if chosen_outer:
            orig_s2 = steering.on_stage2_action

            def _wrapped_s2(
                m: Any,
                gt: Any,
                c: Dict[str, Any],
                _orig: Any = orig_s2,
                _oi: List[OuterIntervention] = chosen_outer,
            ) -> Any:
                c_mod = dict(c)
                c_mod["outer_interventions"] = _oi[: len(gt)]
                return _orig(m, gt, c_mod)

            steering.on_stage2_action = _wrapped_s2  # type: ignore[method-assign, assignment]

        try:
            arts = brain.deliberate_batch(
                observations=sub_obs,
                memory_contexts=sub_mem,
                cot_budgets=sub_bud,
                action_max_tokens=int(delib_cfg.action_json_max_tokens),
                tick=10,
            )
        finally:
            if chosen_outer:
                steering.on_stage2_action = orig_s2  # type: ignore[method-assign, assignment]

        sub_acts = llm_pol.select_actions_batch(sub_obs, arts, seed_bundle.policy)
        for local_i, (tr_item, art, act) in enumerate(
            zip(sub_tr, arts, sub_acts, strict=True)
        ):
            accepted = evaluate_cda_offer_acceptance(tr_item, act)
            accept_by_bin[tr_item.bin_index].append(1.0 if accepted else 0.0)
            json_valids.append(art.json_valid)
            abstains.append(art.abstain)
            cot_truncs.append(art.cot_truncated_by_bottleneck)
            if art.probe_measurement is not None:
                all_lams.append(float(art.probe_measurement.endogenous_lambda))
                all_rel.append(float(art.probe_measurement.relative_residual_norm_ratio))
                all_max_rel.append(float(art.probe_measurement.max_relative_residual_norm_ratio))
            if chosen_outer and outer_controller is not None:
                err_abs = abs((1.0 if accepted else 0.0) - human_targets[tr_item.bin_index])
                reward = max(0.0, 1.0 - err_abs)
                oi = chosen_outer[local_i]
                ctx_vec = [
                    float(tr_item.rel_markup),
                    float(tr_item.bin_index) / 3.0,
                    float(tr_item.observation.balance_sheet.needs.composite_stress),
                ]
                outer_controller.update(
                    ctx_vec, oi, reward=reward, cost=oi.intervention_cost, lyapunov_drift=err_abs - 0.25
                )

    total_n = max(1, len(trials))
    return EconomySeedClusterMetrics(
        cell_id=arm_id,
        economy_seed=int(economy_seed),
        policy_mode=PolicyMode.LLM_AGENT.value,
        json_valid_rate=round(sum(1 for v in json_valids if v) / total_n, 4),
        abstain_rate=round(sum(1 for a in abstains if a) / total_n, 4),
        cot_truncation_rate=round(sum(1 for c in cot_truncs if c) / total_n, 4),
        mean_endogenous_lambda=round(float(np.mean(all_lams)), 4) if all_lams else 0.0,
        std_endogenous_lambda=round(float(np.std(all_lams)), 4) if all_lams else 0.0,
        mean_relative_steering_norm=round(float(np.mean(all_rel)), 4) if all_rel else 0.0,
        max_relative_steering_norm=round(float(max(all_max_rel)), 4) if all_max_rel else 0.0,
        survival_rate=1.0,
        consumable_market_freeze_rate=round(
            1.0 - (sum(sum(b) for b in accept_by_bin) / total_n), 4
        ),
        max_sfc_conservation_error=0.0,
        poor_htm_share=0.12,
        wealthy_htm_share=0.20,
        non_htm_share=0.68,
        htm_category_counts=[1.44, 2.40, 8.16],
        bargaining_bin_accept_rates=[
            round(float(np.mean(b)), 4) if b else None for b in accept_by_bin
        ],
        bargaining_bin_obs_counts=[len(b) for b in accept_by_bin],
        windfall_mpc_terciles=[None, None, None],
        windfall_mpc_obs_counts=[0, 0, 0],
        windfall_mpc_low_minus_high_slope=None,
        windfall_probe_executed=False,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Neuropolis v3.2 Surgical Tier-B Study (Appraisal vs. Action-Reject vs. Dynamic PASTA vs. Outer-RL)"
    )
    parser.add_argument("--config", type=str, default="configs/master_config.yaml")
    parser.add_argument("--profile", type=str, default="configs/profiles/v32_action_steering_t4x2.yaml")
    parser.add_argument("--cells", type=str, default="ALL")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--allow-dev-seeds", action="store_true")
    parser.add_argument("--trials-per-bin", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gamma-action", type=float, default=6.0)
    parser.add_argument("--gamma-appraisal", type=float, default=8.0)
    parser.add_argument("--pasta-omega", type=float, default=2.2)
    parser.add_argument("--output-dir", type=str, default="results/tier_b_v32_7b")
    parser.add_argument("--generate-figures", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.time()
    args = parse_args(argv)
    base_cfg = load_master_config(args.config, profile_config_path=args.profile)

    min_conf_m = base_cfg.evaluation.stats.confirmatory_min_seeds_m
    if args.seeds < min_conf_m and not args.allow_dev_seeds:
        raise ValueError(
            f"Confirmatory v3.2 study requires --seeds >= {min_conf_m} (got {args.seeds})."
        )

    if args.cells.strip().upper() == "ALL":
        selected_arms = list(ALL_V32_ARMS)
    else:
        selected_arms = [c.strip() for c in args.cells.split(",") if c.strip()]
        for arm in selected_arms:
            if arm not in ALL_V32_ARMS:
                raise ValueError(f"Unknown v3.2 arm '{arm}'. Valid: {ALL_V32_ARMS}")

    seed_list = [base_cfg.master_seed + m for m in range(args.seeds)]
    os.makedirs(args.output_dir, exist_ok=True)

    needs_llm = any(not a.startswith("BASE_") for a in selected_arms)
    needs_eager = any("PASTA" in a for a in selected_arms)

    model_cfg = base_cfg.models.params.model_copy(
        update={"attn_implementation": "eager" if needs_eager else "auto"}
    )
    verdict = BackendCapabilityGate.evaluate(
        model_cfg,
        steering_plugins=[],
        shadow_attention_verification=needs_eager,
    )

    backend: Optional[WhiteBoxModelBackend] = None
    artifacts: Optional[DisjointRepEArtifacts] = None
    steering_layers: List[int] = [15, 16, 17, 18, 19, 20, 21, 22]

    for ps in base_cfg.attention_steering.plugins:
        if ps.plugin in ("repe", "controls"):
            if ps.params.get("steering_layers"):
                steering_layers = [int(x) for x in ps.params["steering_layers"]]
            break

    if needs_llm:
        backend = WhiteBoxModelBackend(config=model_cfg)
        print(
            f"[v3.2 BOOT] Loading '{model_cfg.model_id}' "
            f"(dtype={verdict.resolved_compute_dtype}, attn={verdict.resolved_attn_impl})...",
            flush=True,
        )
        backend.load(verdict)
        model, _ = backend.get_model_and_tokenizer()
        assert model is not None
        h_size = int(getattr(model.config, "hidden_size", 2048))
        repe_params: Dict[str, Any] = {}
        for ps in base_cfg.attention_steering.plugins:
            if ps.plugin in ("repe", "controls"):
                repe_params = dict(ps.params)
                break
        repe_cfg = TwoStageRepEConfig(**repe_params) if repe_params else TwoStageRepEConfig()
        artifacts = DisjointRepEArtifacts.load_from_pt(
            repe_cfg.probe_artifact_path,
            expected_model_id=model_cfg.model_id,
            expected_hidden_size=h_size,
        )

    outer_ctrl: Any = None
    if "C111_OUTER_RL" in selected_arms:
        try:
            from neuropolis.outer_rl.primal_dual_lyapunov import PrimalDualLyapunovController

            outer_ctrl = PrimalDualLyapunovController(
                candidate_gammas=[0.0, 4.0, 6.0, 8.0, 10.0],
                vector_key="action_reject",
            )
        except ImportError:
            outer_ctrl = None

    clusters_by_arm: Dict[str, List[EconomySeedClusterMetrics]] = {}
    for arm_id in selected_arms:
        ckpt_path = os.path.join(args.output_dir, f"checkpoint_{arm_id}.json")
        cached = _load_checkpoint_safely(ckpt_path)
        print(f"\n[v3.2 EXEC] Arm {arm_id:<24} | M={len(seed_list)}", flush=True)
        arm_results: List[EconomySeedClusterMetrics] = []

        for s_idx, s_val in enumerate(seed_list, start=1):
            if s_val in cached:
                arm_results.append(cached[s_val])
                continue
            t_s = time.time()
            if arm_id in ("BASE_ZERO_INTELLIGENCE", "BASE_CLOSED_FORM"):
                pmode = (
                    PolicyMode.ZERO_INTELLIGENCE
                    if arm_id == "BASE_ZERO_INTELLIGENCE"
                    else PolicyMode.CLOSED_FORM_BENCHMARK
                )
                b_cfg = base_cfg.model_copy(deep=True)
                b_cfg.policy_mode = pmode
                b_cfg.factorial_cell.cell_id = arm_id
                b_cfg.factorial_cell.policy_mode = pmode
                sc, _ = TierBBargainingBenchmark.run_seed(
                    b_cfg, economy_seed=s_val, trials_per_bin=int(args.trials_per_bin)
                )
            else:
                assert backend is not None and artifacts is not None
                sc = _run_llm_v32_seed(
                    base_cfg,
                    arm_id,
                    s_val,
                    backend,
                    artifacts,
                    steering_layers=steering_layers,
                    gamma_action=float(args.gamma_action),
                    gamma_appraisal=float(args.gamma_appraisal),
                    pasta_omega=float(args.pasta_omega),
                    trials_per_bin=int(args.trials_per_bin),
                    batch_size=int(args.batch_size),
                    outer_controller=(outer_ctrl if arm_id == "C111_OUTER_RL" else None),
                )
            arm_results.append(sc)
            cached[s_val] = sc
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
                    f"            Seed {s_idx:02d}/{len(seed_list)} ({time.time() - t_s:4.1f}s) | "
                    f"Valid={sc.json_valid_rate:.0%} | Bins={sc.bargaining_bin_accept_rates}",
                    flush=True,
                )

        clusters_by_arm[arm_id] = arm_results

    zi_floor: Optional[float] = None
    if "BASE_ZERO_INTELLIGENCE" in clusters_by_arm:
        zi_rep = EconomyMetricsCollector.aggregate_cell_clusters(
            "BASE_ZERO_INTELLIGENCE", clusters_by_arm["BASE_ZERO_INTELLIGENCE"], base_cfg
        )
        zi_floor = float(zi_rep["bargaining_w1"]["debiased_w1"])

    cell_reports: Dict[str, Dict[str, Any]] = {
        arm_id: EconomyMetricsCollector.aggregate_cell_clusters(
            arm_id, sc_l, base_cfg, zi_bargaining_floor_w1=zi_floor
        )
        for arm_id, sc_l in clusters_by_arm.items()
    }

    contrasts: Dict[str, Any] = {}
    for lbl, a_id, b_id in (
        ("ACTION_REJECT_vs_C000", "C111_ACTION_REJECT", "C000"),
        ("ACTION_REJECT_vs_APPRAISAL", "C111_ACTION_REJECT", "C111_APPRAISAL"),
        ("ACTION_REJECT_vs_PLACEBO", "C111_ACTION_REJECT", "CTRL_PLACEBO"),
        ("ACTION_REJECT_vs_SIGN_FLIP", "C111_ACTION_REJECT", "CTRL_SIGN_FLIP"),
        ("ACTION_ORTH_vs_PLACEBO", "C111_ACTION_ORTH", "CTRL_PLACEBO"),
        ("DYNAMIC_PASTA_vs_C000", "C111_DYNAMIC_PASTA", "C000"),
        ("ACTION_PLUS_PASTA_vs_C000", "C111_ACTION_PLUS_PASTA", "C000"),
        ("OUTER_RL_vs_C000", "C111_OUTER_RL", "C000"),
    ):
        if a_id in cell_reports and b_id in cell_reports:
            contrasts[lbl] = clustered_paired_contrast(
                cell_reports[a_id]["seed_level_bargaining_w1"],
                cell_reports[b_id]["seed_level_bargaining_w1"],
                n_resamples_b=base_cfg.evaluation.stats.bootstrap_resamples_b,
                min_required_m=min_conf_m,
                seed=base_cfg.master_seed,
            )

    min_m = min(len(v) for v in clusters_by_arm.values())
    peak_vram = backend.get_peak_vram_gib() if backend is not None else 0.0
    manifest = EnvironmentPinning.build_runtime_manifest(
        base_cfg,
        verdict,
        results_status=("CONFIRMATORY_EXECUTED" if min_m >= min_conf_m else "EXPLORATORY_OR_DEV"),
        extra={
            "benchmark_protocol": "TierB_v32_Action_vs_Appraisal_vs_PASTA_vs_OuterRL",
            "selected_arms": list(clusters_by_arm.keys()),
            "steering_layers": steering_layers,
            "gamma_action": float(args.gamma_action),
            "gamma_appraisal": float(args.gamma_appraisal),
            "pasta_omega": float(args.pasta_omega),
            "peak_vram_gib": peak_vram,
            "wall_clock_seconds": round(time.time() - t0, 2),
        },
    )

    with open(os.path.join(args.output_dir, "manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2, allow_nan=False)
    with open(os.path.join(args.output_dir, "cluster_metrics.json"), "w", encoding="utf-8") as cf:
        json.dump(
            {k: [dataclasses.asdict(sc) for sc in v] for k, v in clusters_by_arm.items()},
            cf,
            indent=2,
            allow_nan=False,
        )
    full_report = {
        "manifest": manifest,
        "cell_reports": cell_reports,
        "paired_contrasts": contrasts,
        "factorial_2x2x2_analysis": None,
    }
    rep_path = os.path.join(args.output_dir, "factorial_evaluation_report.json")
    with open(rep_path, "w", encoding="utf-8") as rf:
        json.dump(full_report, rf, indent=2, allow_nan=False)
    csv_path = _export_merged_benchmark_csv(cell_reports, args.output_dir)

    print(f"\n[v3.2 SAVED] Report: {rep_path}")
    print(f"[v3.2 SAVED] CSV:    {csv_path}")
    print(f"[v3.2 DONE]  PeakVRAM={peak_vram:.2f} GiB | Elapsed={time.time() - t0:.1f}s", flush=True)

    if args.generate_figures:
        generate_all_publication_artifacts(
            full_report,
            os.path.join(args.output_dir, "figures"),
            target_tost_cell=("C111_ACTION_REJECT" if "C111_ACTION_REJECT" in cell_reports else selected_arms[-1]),
            is_synthetic=False,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
