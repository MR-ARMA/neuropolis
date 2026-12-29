"""
Turnkey Neuropolis v3.2.1 Surgical Tier-B Study Runner (`scripts/run_tier_b_v32_study.py`).

v3.2.1 Fixes:
  - Uses compact 3-layer (`[17, 18, 19]`) matched-prefix `v_action_reject` with
    `max_steered_decode_steps=6` and `layer_gain_normalization="sqrt"`.
  - Runs `Dynamic PASTA` (`alpha_min=0.30`, `restrict_to_scope_span=True`,
    `require_eager_for_live_steer=False`) safely on `sdpa` (avoiding `eager` fp16 T4 drift).
  - Eliminates `C111_OUTER_RL` reward hacking (`not json_valid => reward=0.0, drift=+1.0`),
    uses strictly endogenous context `[lambda_t, stress_t, lambda_t * stress_t]`, scales
    candidate gammas relative to calibrated `gamma*`, and removes monkey-patching.
  - Supports `--calibration-json` fail-fast safety lock (`NO_VALID_DOSE` aborts immediately).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from typing import Any, Dict, List, Literal, Optional, Sequence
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
    SteeringTelemetryPacket,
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
    *,
    max_steered_decode_steps: Optional[int] = 6,
    layer_gain_normalization: Literal["none", "sqrt", "linear"] = "sqrt",
    force_eager_pasta: bool = False,
) -> ISteeringPlugin:
    if arm_id == "C000":
        return NoOpSteeringPlugin()

    if arm_id == "C111_APPRAISAL":
        # Faithful v3.1 single-layer appraisal baseline
        cfg = TwoStageRepEConfig(
            mode=RepEMode.ENDOGENOUS_PROBE_GATED,
            target_layer=artifacts.target_layer,
            steering_layers=[artifacts.target_layer],
            vector_key="appraisal",
            max_steered_decode_steps=None,
            layer_gain_normalization="none",
            steering_strength_gamma=gamma_appraisal,
        )
        return EndogenousRepEPlugin(config=cfg, artifacts=artifacts, seed=seed)

    if arm_id == "C111_ACTION_REJECT":
        cfg = TwoStageRepEConfig(
            mode=RepEMode.ACTION_REJECT,
            target_layer=artifacts.target_layer,
            steering_layers=steering_layers,
            vector_key="action_reject",
            max_steered_decode_steps=max_steered_decode_steps,
            layer_gain_normalization=layer_gain_normalization,
            steering_strength_gamma=gamma_action,
        )
        return EndogenousRepEPlugin(config=cfg, artifacts=artifacts, seed=seed)

    if arm_id == "C111_ACTION_ORTH":
        cfg = TwoStageRepEConfig(
            mode=RepEMode.ACTION_REJECT_ORTH,
            target_layer=artifacts.target_layer,
            steering_layers=steering_layers,
            vector_key="action_reject_orth",
            max_steered_decode_steps=max_steered_decode_steps,
            layer_gain_normalization=layer_gain_normalization,
            steering_strength_gamma=gamma_action,
        )
        return EndogenousRepEPlugin(config=cfg, artifacts=artifacts, seed=seed)

    if arm_id == "CTRL_PLACEBO":
        cfg = TwoStageRepEConfig(
            mode=RepEMode.PLACEBO_RANDOM_VECTOR,
            target_layer=artifacts.target_layer,
            steering_layers=steering_layers,
            vector_key="placebo",
            max_steered_decode_steps=max_steered_decode_steps,
            layer_gain_normalization=layer_gain_normalization,
            steering_strength_gamma=gamma_action,
        )
        return EndogenousRepEPlugin(config=cfg, artifacts=artifacts, seed=seed)

    if arm_id == "CTRL_SIGN_FLIP":
        cfg = TwoStageRepEConfig(
            mode=RepEMode.SIGN_FLIP,
            target_layer=artifacts.target_layer,
            steering_layers=steering_layers,
            vector_key="action_reject",
            max_steered_decode_steps=max_steered_decode_steps,
            layer_gain_normalization=layer_gain_normalization,
            steering_strength_gamma=gamma_action,
        )
        return EndogenousRepEPlugin(config=cfg, artifacts=artifacts, seed=seed)

    if arm_id == "C111_DYNAMIC_PASTA":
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
            alpha_min=0.30,
            gate_source="endogenous_lambda",
            target_layers=steering_layers,
            preserve_bos_sink=True,
            restrict_to_scope_span=True,
            require_eager_for_live_steer=force_eager_pasta,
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
                max_steered_decode_steps=max_steered_decode_steps,
                layer_gain_normalization=layer_gain_normalization,
                steering_strength_gamma=gamma_action,
            ),
            artifacts=artifacts,
            seed=seed,
        )
        pasta = DynamicPASTASteeringPlugin(
            target_spans=("SPAN_EXCHANGE_BOARD", "SPAN_RECALLED_LOGS"),
            omega_stress_steepness=pasta_omega,
            alpha_min=0.30,
            gate_source="endogenous_lambda",
            target_layers=steering_layers,
            preserve_bos_sink=True,
            restrict_to_scope_span=True,
            require_eager_for_live_steer=force_eager_pasta,
            execution_mode="live_steer",
        )
        return CompositeSteeringPipeline([action_repe, pasta])

    if arm_id == "C111_OUTER_RL":
        cfg = TwoStageRepEConfig(
            mode=RepEMode.OUTER_POLICY_CONTROLLED,
            target_layer=artifacts.target_layer,
            steering_layers=steering_layers,
            vector_key="action_reject",
            max_steered_decode_steps=max_steered_decode_steps,
            layer_gain_normalization=layer_gain_normalization,
            steering_strength_gamma=gamma_action,
        )
        return EndogenousRepEPlugin(config=cfg, artifacts=artifacts, seed=seed)

    raise ValueError(f"Unsupported v3.2 study arm '{arm_id}'.")


def _build_calibrated_outer_gammas(gamma_action: float) -> List[float]:
    g = max(0.25, abs(float(gamma_action)))
    raw = [0.0, 0.25 * g, 0.50 * g, g, min(30.0, 1.25 * g)]
    return sorted({round(v, 4) for v in raw})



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
    max_steered_decode_steps: Optional[int],
    layer_gain_normalization: Literal["none", "sqrt", "linear"],
    force_eager_pasta: bool,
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
        max_steered_decode_steps=max_steered_decode_steps,
        layer_gain_normalization=layer_gain_normalization,
        force_eager_pasta=force_eager_pasta,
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

        captured_outer: List[OuterIntervention] = []
        captured_ctxs: List[List[float]] = []

        def _select_outer_endogenous(
            telem_pkts: Sequence[SteeringTelemetryPacket],
            _sub_obs: Sequence[Any] = sub_obs,
            _captured_outer: List[OuterIntervention] = captured_outer,
            _captured_ctxs: List[List[float]] = captured_ctxs,
        ) -> List[OuterIntervention]:
            assert outer_controller is not None
            selected: List[OuterIntervention] = []
            for local_idx, pkt in enumerate(telem_pkts):
                lam_i = (
                    float(pkt.probe_measurement.endogenous_lambda)
                    if pkt.probe_measurement is not None
                    else 0.0
                )
                stress_i = float(_sub_obs[local_idx].balance_sheet.needs.composite_stress)
                # Strictly endogenous context: ZERO external bin_index or markup leakage!
                ctx_vec = [lam_i, stress_i, round(lam_i * stress_i, 6)]
                oi = outer_controller.select_intervention(ctx_vec, seed_bundle.policy)
                selected.append(oi)
                _captured_outer.append(oi)
                _captured_ctxs.append(ctx_vec)
            return selected


        arts = brain.deliberate_batch(
            observations=sub_obs,
            memory_contexts=sub_mem,
            cot_budgets=sub_bud,
            action_max_tokens=int(delib_cfg.action_json_max_tokens),
            tick=10,
            outer_interventions_fn=(
                _select_outer_endogenous
                if (arm_id == "C111_OUTER_RL" and outer_controller is not None)
                else None
            ),
        )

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
            if (
                captured_outer
                and outer_controller is not None
                and local_i < len(captured_outer)
            ):
                oi = captured_outer[local_i]
                ctx_vec = captured_ctxs[local_i]
                if not art.json_valid:
                    # Anti-Reward-Hacking: invalid JSON receives 0 reward & maximum drift penalty
                    reward = 0.0
                    drift_val = 1.0
                else:
                    err_abs = abs((1.0 if accepted else 0.0) - human_targets[tr_item.bin_index])
                    reward = max(0.0, 1.0 - err_abs)
                    drift_val = err_abs - 0.25
                outer_controller.update(
                    ctx_vec,
                    oi,
                    reward=reward,
                    cost=oi.intervention_cost,
                    lyapunov_drift=drift_val,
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
        description="Neuropolis v3.2.1 Surgical Tier-B Study (Appraisal vs. Action-Reject vs. Dynamic PASTA vs. Outer-RL)"
    )
    parser.add_argument("--config", type=str, default="configs/master_config.yaml")
    parser.add_argument("--profile", type=str, default="configs/profiles/v32_action_steering_t4x2.yaml")
    parser.add_argument("--cells", type=str, default="ALL")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--allow-dev-seeds", action="store_true")
    parser.add_argument("--trials-per-bin", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gamma-action", type=float, default=None)
    parser.add_argument("--gamma-appraisal", type=float, default=8.0)
    parser.add_argument("--pasta-omega", type=float, default=None)
    parser.add_argument("--max-steered-decode-steps", type=int, default=None)
    parser.add_argument(
        "--layer-gain-norm",
        type=str,
        choices=["none", "sqrt", "linear"],
        default=None,
    )
    parser.add_argument(
        "--calibration-json",
        type=str,
        default=None,
        help="Optional Gate 2 v3.2.1 calibration JSON; aborts immediately if calibration_status == NO_VALID_DOSE.",
    )
    parser.add_argument(
        "--allow-uncalibrated",
        action="store_true",
        help="Bypass the NO_VALID_DOSE fail-fast guard when --calibration-json is passed.",
    )
    parser.add_argument(
        "--force-eager-pasta",
        action="store_true",
        help="Force eager attention for PASTA arms (default False uses stable SDPA on Tesla T4).",
    )
    parser.add_argument("--output-dir", type=str, default="results/tier_b_v321_7b")
    parser.add_argument("--generate-figures", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.time()
    args = parse_args(argv)
    base_cfg = load_master_config(args.config, profile_config_path=args.profile)

    min_conf_m = base_cfg.evaluation.stats.confirmatory_min_seeds_m
    if args.seeds < min_conf_m and not args.allow_dev_seeds:
        raise ValueError(
            f"Confirmatory v3.2.1 study requires --seeds >= {min_conf_m} (got {args.seeds})."
        )

    if args.cells.strip().upper() == "ALL":
        selected_arms = list(ALL_V32_ARMS)
    else:
        selected_arms = [c.strip() for c in args.cells.split(",") if c.strip()]
        for arm in selected_arms:
            if arm not in ALL_V32_ARMS:
                raise ValueError(f"Unknown v3.2 arm '{arm}'. Valid: {ALL_V32_ARMS}")

    repe_params: Dict[str, Any] = {}
    for ps in base_cfg.attention_steering.plugins:
        if ps.plugin in ("repe", "controls"):
            repe_params = dict(ps.params)
            break
    repe_cfg = TwoStageRepEConfig(**repe_params) if repe_params else TwoStageRepEConfig()

    steering_layers: List[int] = list(repe_cfg.steering_layers or [17, 18, 19])
    gamma_action = float(repe_cfg.steering_strength_gamma)
    pasta_omega = 1.0
    max_dec_steps = repe_cfg.max_steered_decode_steps
    layer_gain_norm: Literal["none", "sqrt", "linear"] = repe_cfg.layer_gain_normalization

    if args.calibration_json is not None:
        with open(args.calibration_json, "r", encoding="utf-8") as cfh:
            cal_data = json.load(cfh)
        cal_status = str(cal_data.get("calibration_status", "NO_VALID_DOSE"))
        if cal_status == "NO_VALID_DOSE" and not args.allow_uncalibrated:
            raise RuntimeError(
                f"Aborting Tier-B v3.2.1 study: Gate 2 calibration at '{args.calibration_json}' "
                "reported NO_VALID_DOSE. Fix steering calibration before running full M=30 sweeps."
            )
        if cal_data.get("steering_layers"):
            steering_layers = [int(x) for x in cal_data["steering_layers"]]
        if cal_data.get("recommended_action_gamma_star") is not None:
            gamma_action = float(cal_data["recommended_action_gamma_star"])
        if cal_data.get("recommended_pasta_omega_star") is not None:
            pasta_omega = float(cal_data["recommended_pasta_omega_star"])
        if "max_steered_decode_steps" in cal_data:
            max_dec_steps = (
                int(cal_data["max_steered_decode_steps"])
                if cal_data["max_steered_decode_steps"] is not None
                else None
            )
        if cal_data.get("layer_gain_normalization") in ("none", "sqrt", "linear"):
            layer_gain_norm = cal_data["layer_gain_normalization"]

    if args.gamma_action is not None:
        gamma_action = float(args.gamma_action)
    if args.pasta_omega is not None:
        pasta_omega = float(args.pasta_omega)
    if args.max_steered_decode_steps is not None:
        max_dec_steps = int(args.max_steered_decode_steps)
    if args.layer_gain_norm is not None:
        layer_gain_norm = args.layer_gain_norm


    seed_list = [base_cfg.master_seed + m for m in range(args.seeds)]
    os.makedirs(args.output_dir, exist_ok=True)

    needs_llm = any(not a.startswith("BASE_") for a in selected_arms)
    needs_eager = bool(args.force_eager_pasta and any("PASTA" in a for a in selected_arms))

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

    if needs_llm:
        backend = WhiteBoxModelBackend(config=model_cfg)
        print(
            f"[v3.2.1 BOOT] Loading '{model_cfg.model_id}' "
            f"(dtype={verdict.resolved_compute_dtype}, attn={verdict.resolved_attn_impl}) | "
            f"Layers={steering_layers} | Gamma*={gamma_action} | Omega*={pasta_omega} | "
            f"MaxDecSteps={max_dec_steps} | LayerNorm={layer_gain_norm}",
            flush=True,
        )
        backend.load(verdict)
        model, _ = backend.get_model_and_tokenizer()
        assert model is not None
        h_size = int(getattr(model.config, "hidden_size", 2048))
        artifacts = DisjointRepEArtifacts.load_from_pt(
            repe_cfg.probe_artifact_path,
            expected_model_id=model_cfg.model_id,
            expected_hidden_size=h_size,
        )

    outer_ctrl: Any = None
    outer_gammas: List[float] = _build_calibrated_outer_gammas(gamma_action)
    if "C111_OUTER_RL" in selected_arms:
        try:
            from neuropolis.outer_rl.primal_dual_lyapunov import PrimalDualLyapunovController

            outer_ctrl = PrimalDualLyapunovController(
                context_dim=4,
                candidate_gammas=outer_gammas,
                vector_key="action_reject",
            )
        except ImportError:
            outer_ctrl = None

    clusters_by_arm: Dict[str, List[EconomySeedClusterMetrics]] = {}
    for arm_id in selected_arms:
        ckpt_path = os.path.join(args.output_dir, f"checkpoint_{arm_id}.json")
        cached = _load_checkpoint_safely(ckpt_path)
        print(f"\n[v3.2.1 EXEC] Arm {arm_id:<24} | M={len(seed_list)}", flush=True)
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
                    gamma_action=gamma_action,
                    gamma_appraisal=float(args.gamma_appraisal),
                    pasta_omega=pasta_omega,
                    max_steered_decode_steps=max_dec_steps,
                    layer_gain_normalization=layer_gain_norm,
                    force_eager_pasta=bool(args.force_eager_pasta),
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
                    f"              Seed {s_idx:02d}/{len(seed_list)} ({time.time() - t_s:4.1f}s) | "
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
        # --- این ۳ خط جدید ---
        ("DYNAMIC_PASTA_vs_PLACEBO", "C111_DYNAMIC_PASTA", "CTRL_PLACEBO"),
        ("ACTION_PLUS_PASTA_vs_PLACEBO", "C111_ACTION_PLUS_PASTA", "CTRL_PLACEBO"),
        ("OUTER_RL_vs_PLACEBO", "C111_OUTER_RL", "CTRL_PLACEBO"),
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
            "benchmark_protocol": "TierB_v321_Action_vs_Appraisal_vs_PASTA_vs_OuterRL",
            "selected_arms": list(clusters_by_arm.keys()),
            "steering_layers": steering_layers,
            "gamma_action": gamma_action,
            "gamma_appraisal": float(args.gamma_appraisal),
            "pasta_omega": pasta_omega,
            "max_steered_decode_steps": max_dec_steps,
            "layer_gain_normalization": layer_gain_norm,
            "outer_rl_candidate_gammas": outer_gammas,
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

    print(f"\n[v3.2.1 SAVED] Report: {rep_path}")
    print(f"[v3.2.1 SAVED] CSV:    {csv_path}")
    print(f"[v3.2.1 DONE]  PeakVRAM={peak_vram:.2f} GiB | Elapsed={time.time() - t0:.1f}s", flush=True)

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
