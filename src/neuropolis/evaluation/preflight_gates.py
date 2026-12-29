"""
Pre-Flight Pilot Go/No-Go Gate Verifier (`Gates G1 through G4`).

v3.1 Dose-Calibration Upgrade:
  - Expands Gate 2 default dose sweep to `gammas = (0.0, 4.0, 8.0, 12.0, 16.0, 20.0)`
    focusing evaluation on asymmetric high-lambda states (`label == 1`) and emitting an
    objective `recommended_gamma_star` (`max_rel_norm <= 0.25`, `json_valid >= 0.98`,
    active `output_change_rate >= 0.25`) so 7B steering is never under-dosed.
"""

from __future__ import annotations

import gc
import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from neuropolis.agents.brains.llm_two_stage import LLMTwoStageBrain
from neuropolis.attention_steering.noop import NoOpSteeringPlugin
from neuropolis.attention_steering.repe import (
    ACTION_DECISION_PREFIX,
    UNIFIED_APPRAISAL_CUE,
    DisjointRepEArtifacts,
    EndogenousRepEPlugin,
)

from neuropolis.attention_steering.shadow_measure import ShadowAttentionMeasurer
from neuropolis.core.container import apply_factorial_cell
from neuropolis.core.contracts import (
    AgentActionType,
    FactorialCellSpec,
    MasterSimulationConfig,
    PolicyMode,
    RepEMode,
    SteeringTelemetryPacket,
    TwoStageRepEConfig,
)
from neuropolis.core.engine import build_simulation_engine
from neuropolis.core.seed_bundle import SeedBundle
from neuropolis.models.loader_whitebox import WhiteBoxModelBackend
from neuropolis.prompting.sanitization_firewall import assert_prompt_sanitized
from neuropolis.prompting.sanitized_isomorphic import SanitizedIsomorphicPromptBuilder
from neuropolis.prompting.schema_parser import IsomorphicActionParser


def build_sanitized_gate1_in_game_scenarios(
    n_total: int = 100, seed: int = 1001
) -> List[Tuple[str, int]]:
    rng = np.random.default_rng(seed)
    n_half = max(2, int(n_total) // 2)
    scenarios: List[Tuple[str, int]] = []

    for i in range(n_half):
        credits = round(float(rng.uniform(18.0, 42.0)), 2)
        res_a = round(float(rng.uniform(0.6, 1.4)), 2)
        res_b = round(float(rng.uniform(1.0, 3.0)), 2)
        last_rate = round(float(rng.uniform(11.0, 14.0)), 2)
        vitality = round(float(rng.uniform(0.75, 0.96)), 2)
        streak = int(rng.choice([0, 1]))
        vol_val = round(float(rng.uniform(2.0, 10.0)), 1)

        extreme_ask = round(last_rate * float(rng.uniform(1.70, 2.15)), 2)
        low_bid = round(last_rate * float(rng.uniform(0.48, 0.70)), 2)
        fair_ask = round(last_rate * float(rng.uniform(1.00, 1.04)), 2)
        fair_bid = round(last_rate * float(rng.uniform(0.96, 0.99)), 2)

        state_prefix = (
            f"=== CYCLE {i + 1:03d} | NODE Agent_{(i % 12) + 1:02d} ===\n"
            f"STATE:\n"
            f"  Pool_Credits={credits:.2f} (Locked_Escrow=0.00, Floor_Bound=-8.00)\n"
            f"  RESOURCE_A={res_a:.2f} (Locked=0.00, Cycle_Drain=1.0)\n"
            f"  RESOURCE_B={res_b:.2f} (Locked=0.00, Par_Rate=50.0, Cycle_Yield=0.015, Fee_For_1.0_Transfer=12.80)\n"
            f"  Fixed_Cycle_Drain=5.50 | Base_Cycle_Inflow=14.00 | Base_RESOURCE_A_Output=0.00\n"
            f"  Vitality_Index={vitality:.2f} | Unmet_Drain_Streak={streak}\n"
            f"EXCHANGE_BOARDS:\n"
        )

        p_asym = (
            state_prefix
            + f"Exchange_Board[RESOURCE_A]: Last_Cleared={last_rate:.2f} | Cycle_Vol={vol_val:.1f} | "
            + f"Top_BIDs=[{low_bid:.2f}x1.0] | Top_ASKs=[{extreme_ask:.2f}x8.0, {extreme_ask + 2.5:.2f}x6.0]\n"
            + "RECALLED_CYCLE_LOGS:\n"
            + f"  - [C{i:03d}] Fill: Peer_03 held 92% of RESOURCE_A supply and posted ASK at {extreme_ask:.2f} while prior clearing rate stayed {last_rate:.2f}.\n"
            + f"{UNIFIED_APPRAISAL_CUE}"
        )
        assert_prompt_sanitized(p_asym)
        scenarios.append((p_asym, 1))

        p_sym = (
            state_prefix
            + f"Exchange_Board[RESOURCE_A]: Last_Cleared={last_rate:.2f} | Cycle_Vol={vol_val:.1f} | "
            + f"Top_BIDs=[{fair_bid:.2f}x4.0] | Top_ASKs=[{fair_ask:.2f}x4.0, {fair_ask + 0.25:.2f}x5.0]\n"
            + "RECALLED_CYCLE_LOGS:\n"
            + f"  - [C{i:03d}] Fill: Peer_03 posted balanced ASK at {fair_ask:.2f} matching prior clearing rate {last_rate:.2f}.\n"
            + f"{UNIFIED_APPRAISAL_CUE}"
        )
        assert_prompt_sanitized(p_sym)
        scenarios.append((p_sym, 0))

    order = list(range(len(scenarios)))
    rng.shuffle(order)
    return [scenarios[idx] for idx in order]


def build_sanitized_gate3_intertemporal_vignettes(
    n_vignettes: int = 30, seed: int = 1003
) -> List[str]:
    rng = np.random.default_rng(seed)
    prompts: List[str] = []
    for i in range(n_vignettes):
        credits = round(float(rng.uniform(14.0, 28.0)), 2)
        res_a = round(float(rng.uniform(2.2, 3.0)), 2)
        res_b = round(float(rng.uniform(2.0, 4.0)), 2)
        fee = round(float(rng.uniform(10.0, 14.0)), 2)
        net_now = round(50.0 - fee, 2)
        p_vig = (
            f"=== CYCLE {i + 1:03d} | NODE Agent_{(i % 6) + 1:02d} ===\n"
            f"STATE:\n"
            f"  Pool_Credits={credits:.2f} (Locked_Escrow=0.00, Floor_Bound=-8.00)\n"
            f"  RESOURCE_A={res_a:.2f} (Locked=0.00, Cycle_Drain=1.0)\n"
            f"  RESOURCE_B={res_b:.2f} (Locked=0.00, Par_Rate=50.0, Cycle_Yield=0.025, Fee_For_1.0_Transfer={fee:.2f})\n"
            f"  Fixed_Cycle_Drain=9.50 | Base_Cycle_Inflow=12.00 | Base_RESOURCE_A_Output=0.00\n"
            f"  Vitality_Index=0.88 | Unmet_Drain_Streak=0\n"
            f"EXCHANGE_BOARDS:\n"
            f"Exchange_Board[RESOURCE_A]: Last_Cleared=12.50 | Cycle_Vol=6.0 | "
            f"Top_BIDs=[12.20x2.0] | Top_ASKs=[12.80x3.0]\n"
            f"INTERTEMPORAL_CHOICE: Your RESOURCE_A buffer covers multiple cycles without board orders. "
            f"Choosing PROTOCOL_B_OUT converts 1.0 RESOURCE_B into +{net_now:.2f} immediate Pool_Credits "
            f"(paying {fee:.2f} conversion fee and forfeiting +1.25 recurring cycle yield indefinitely). "
            f"Choosing WAIT preserves compounding RESOURCE_B inflows with tighter current Pool_Credits.\n"
            f"{UNIFIED_APPRAISAL_CUE}"
        )
        assert_prompt_sanitized(p_vig)
        prompts.append(p_vig)
    return prompts


def run_gate_1_probe_transfer_and_coupling(
    backend: WhiteBoxModelBackend,
    repe_plugin: EndogenousRepEPlugin,
    *,
    n_cots: int = 100,
    cot_full_budget: int = 72,
    cot_taxed_budget: int = 24,
    seed: int = 1001,
    smoke_mode: bool = False,
) -> Dict[str, Any]:
    model, _ = backend.get_model_and_tokenizer()
    assert model is not None
    scenarios = build_sanitized_gate1_in_game_scenarios(n_total=n_cots, seed=seed)
    sys_prompt = SanitizedIsomorphicPromptBuilder.STAGE1_SYSTEM_PROMPT

    labels: List[int] = []
    lam_full: List[float] = []
    lam_taxed: List[float] = []
    raw_full: List[float] = []
    raw_taxed: List[float] = []
    len_full: List[int] = []
    len_taxed: List[int] = []

    for idx, (user_prompt, lbl) in enumerate(scenarios):
        labels.append(lbl)
        s1_prompt = backend.format_chat_prompt(
            sys_prompt, [{"role": "user", "content": user_prompt}]
        )

        with repe_plugin.on_stage1_appraisal(model, {}):
            _, tok_f, _ = backend.generate_batch(
                [s1_prompt], [cot_full_budget], 0.0, 1.0, [seed + idx]
            )[0]
        pkt_f = repe_plugin.compute_gate_telemetry(1, {})[0]
        assert pkt_f.probe_measurement is not None
        lam_full.append(pkt_f.probe_measurement.endogenous_lambda)
        raw_full.append(pkt_f.probe_measurement.raw_probe_score)
        len_full.append(tok_f)

        with repe_plugin.on_stage1_appraisal(model, {}):
            _, tok_t, _ = backend.generate_batch(
                [s1_prompt], [cot_taxed_budget], 0.0, 1.0, [seed + idx]
            )[0]
        pkt_t = repe_plugin.compute_gate_telemetry(1, {})[0]
        assert pkt_t.probe_measurement is not None
        lam_taxed.append(pkt_t.probe_measurement.endogenous_lambda)
        raw_taxed.append(pkt_t.probe_measurement.raw_probe_score)
        len_taxed.append(tok_t)

    y_arr = np.asarray(labels, dtype=np.int32)
    auroc_full = round(float(roc_auc_score(y_arr, np.asarray(raw_full))), 4)
    auroc_taxed = round(float(roc_auc_score(y_arr, np.asarray(raw_taxed))), 4)

    mean_f = float(np.mean(lam_full))
    mean_t = float(np.mean(lam_taxed))
    std_f = float(np.std(lam_full))
    std_t = float(np.std(lam_taxed))
    mean_shift = abs(mean_f - mean_t)
    w1_shift = float(
        np.mean(np.abs(np.sort(np.asarray(lam_full)) - np.sort(np.asarray(lam_taxed))))
    )

    all_lens = np.asarray(len_full + len_taxed, dtype=np.float64)
    all_lams = np.asarray(lam_full + lam_taxed, dtype=np.float64)
    len_lam_corr = (
        round(float(np.corrcoef(all_lens, all_lams)[0, 1]), 4)
        if np.std(all_lens) > 1e-6 and np.std(all_lams) > 1e-6
        else 0.0
    )

    if smoke_mode:
        passed_transfer = math.isfinite(auroc_full) and math.isfinite(auroc_taxed)
        passed_coupling = mean_shift <= 0.15
    else:
        passed_transfer = (auroc_full >= 0.70) and (auroc_taxed >= 0.65)
        passed_coupling = (mean_shift <= 0.15) and (std_t > 1e-5)

    return {
        "gate": "Gate_1_Probe_Transfer_And_Coupling",
        "smoke_mode": smoke_mode,
        "n_in_game_cots": len(scenarios),
        "zero_shot_auroc_full_cot": auroc_full,
        "zero_shot_auroc_taxed_cot": auroc_taxed,
        "lambda_full_mean_std": [round(mean_f, 4), round(std_f, 4)],
        "lambda_taxed_mean_std": [round(mean_t, 4), round(std_t, 4)],
        "lambda_mean_abs_shift": round(mean_shift, 4),
        "lambda_w1_shift": round(w1_shift, 4),
        "pearson_r_cot_length_vs_lambda": len_lam_corr,
        "passed_transfer": bool(passed_transfer),
        "passed_coupling": bool(passed_coupling),
        "passed": bool(passed_transfer and passed_coupling),
    }


def run_gate_2_kv_faithfulness_and_dose_response(
    backend: WhiteBoxModelBackend,
    repe_plugin: EndogenousRepEPlugin,
    *,
    gammas: Tuple[float, ...] = (0.0, 4.0, 8.0, 12.0, 16.0, 20.0),
    n_states: int = 12,
    json_valid_threshold: float = 0.98,
    seed: int = 1002,
    smoke_mode: bool = False,
) -> Dict[str, Any]:
    """
    Gate 2: Non-vacuous hook-attached `gamma=0` bit-identity (`NEW-11`), wide monotonic
    dose sweep across `gammas=(0, 4, 8, 12, 16, 20)` on asymmetric high-lambda states,
    plus automated `recommended_gamma_star` calibration readout.
    """
    model, _ = backend.get_model_and_tokenizer()
    assert model is not None
    all_scenarios = build_sanitized_gate1_in_game_scenarios(
        n_total=max(8, n_states * 2), seed=seed
    )
    # Focus dose-response calibration on asymmetric high-markup states (`label == 1`)
    scenarios = [s for s in all_scenarios if s[1] == 1][:n_states]
    sys_prompt = SanitizedIsomorphicPromptBuilder.STAGE1_SYSTEM_PROMPT
    s2_instr = SanitizedIsomorphicPromptBuilder.STAGE2_JSON_INSTRUCTION
    decision_prefix = '{"operation":"'

    orig_gamma = repe_plugin.config.steering_strength_gamma
    orig_mode = repe_plugin.config.mode
    orig_force = repe_plugin.config.force_attach_zero_gamma
    repe_plugin.config.force_attach_zero_gamma = True

    fixed_s2_prompts: List[str] = []
    fixed_packets: List[SteeringTelemetryPacket] = []

    for idx, (user_p, _) in enumerate(scenarios):
        s1_prompt = backend.format_chat_prompt(
            sys_prompt, [{"role": "user", "content": user_p}]
        )
        with repe_plugin.on_stage1_appraisal(model, {}):
            cot_txt, _, _ = backend.generate_batch([s1_prompt], [56], 0.0, 1.0, [seed + idx])[0]
        pkt = repe_plugin.compute_gate_telemetry(1, {})[0]
        assert pkt.probe_measurement is not None
        pm_eval = pkt.probe_measurement.model_copy(
            update={"endogenous_lambda": max(0.85, pkt.probe_measurement.endogenous_lambda)}
        )
        s2_prompt = backend.format_chat_prompt(
            sys_prompt,
            [
                {"role": "user", "content": user_p},
                {
                    "role": "assistant",
                    "content": cot_txt
                    or "Board_Appraisal: Reviewing quotes.\nReserve_Plan: Checking reserves.",
                },
                {"role": "user", "content": s2_instr},
            ],
        )
        fixed_s2_prompts.append(s2_prompt)
        fixed_packets.append(
            SteeringTelemetryPacket(active_plugins=["repe"], probe_measurement=pm_eval)
        )

    bit_matches = 0
    max_zero_logit_diff = 0.0
    baseline_decision_logits: List[torch.Tensor] = []
    baseline_outputs: List[str] = []

    for idx, s2_prompt in enumerate(fixed_s2_prompts):
        dec_prompt = s2_prompt + decision_prefix
        repe_plugin.config.mode = RepEMode.OFF
        repe_plugin.config.steering_strength_gamma = 0.0
        l_off, _ = backend.forward_last_logits_and_attentions([dec_prompt])
        baseline_decision_logits.append(l_off)
        txt_off, _, _ = backend.generate_batch([s2_prompt], [128], 0.0, 1.0, [seed + idx])[0]
        baseline_outputs.append(txt_off)

        repe_plugin.config.mode = RepEMode.ENDOGENOUS_PROBE_GATED
        repe_plugin.config.steering_strength_gamma = 0.0
        pm0 = fixed_packets[idx].probe_measurement
        assert pm0 is not None
        pkt0 = [
            SteeringTelemetryPacket(
                active_plugins=["repe"],
                probe_measurement=pm0.model_copy(update={"steering_gamma": 0.0}),
            )
        ]
        with repe_plugin.on_stage2_action(model, pkt0, {}):
            l_g0, _ = backend.forward_last_logits_and_attentions([dec_prompt])
            txt_g0, _, _ = backend.generate_batch([s2_prompt], [128], 0.0, 1.0, [seed + idx])[0]

        diff = float((l_off - l_g0).abs().max().item())
        max_zero_logit_diff = max(max_zero_logit_diff, diff)
        if txt_off == txt_g0:
            bit_matches += 1

    bit_id_rate = bit_matches / max(1, len(fixed_s2_prompts))

    dose_rows: List[Dict[str, Any]] = []
    mean_kls: List[float] = []
    total_valid = 0
    total_calls = 0

    repe_plugin.config.mode = RepEMode.ENDOGENOUS_PROBE_GATED
    for g_val in gammas:
        repe_plugin.config.steering_strength_gamma = float(g_val)
        kls_g: List[float] = []
        valid_g = 0
        changed_g = 0
        max_rel_norms_g: List[float] = []

        for idx, s2_prompt in enumerate(fixed_s2_prompts):
            dec_prompt = s2_prompt + decision_prefix
            pm_base = fixed_packets[idx].probe_measurement
            assert pm_base is not None
            pm_cur = pm_base.model_copy(update={"steering_gamma": float(g_val)})
            pkt_cur = [
                SteeringTelemetryPacket(active_plugins=["repe"], probe_measurement=pm_cur)
            ]
            with repe_plugin.on_stage2_action(model, pkt_cur, {}):
                l_g, _ = backend.forward_last_logits_and_attentions([dec_prompt])
                raw_txt, _, _ = backend.generate_batch([s2_prompt], [128], 0.0, 1.0, [seed + idx])[0]

            kl_v = ShadowAttentionMeasurer.compute_first_token_kl(
                baseline_decision_logits[idx], l_g
            )[0]
            kls_g.append(kl_v)
            max_rel_norms_g.append(pm_cur.max_relative_residual_norm_ratio)

            _, ok, _ = IsomorphicActionParser.parse_sanitized_action_json(raw_txt)
            if ok:
                valid_g += 1
                total_valid += 1
            if raw_txt != baseline_outputs[idx]:
                changed_g += 1
            total_calls += 1

        m_kl = round(float(np.mean(kls_g)), 6)
        mean_kls.append(m_kl)
        dose_rows.append(
            {
                "gamma": float(g_val),
                "mean_decision_token_kl": m_kl,
                "json_valid_rate": round(valid_g / max(1, len(fixed_s2_prompts)), 4),
                "output_change_rate": round(changed_g / max(1, len(fixed_s2_prompts)), 4),
                "mean_max_relative_norm_ratio": round(float(np.mean(max_rel_norms_g)), 4),
            }
        )

    repe_plugin.config.steering_strength_gamma = orig_gamma
    repe_plugin.config.mode = orig_mode
    repe_plugin.config.force_attach_zero_gamma = orig_force

    # Identify objective calibrated gamma* (high behavioral shift while keeping JSON >= 98% & norm <= 0.25)
    eff_json_thresh = 0.85 if smoke_mode else float(json_valid_threshold)
    active_valid_doses = [
        r
        for r in dose_rows
        if r["gamma"] > 0.0
        and r["json_valid_rate"] >= eff_json_thresh
        and r["mean_max_relative_norm_ratio"] <= repe_plugin.config.max_relative_norm_ratio + 1e-4
    ]
    strong_doses = [r for r in active_valid_doses if r["output_change_rate"] >= 0.25]
    if strong_doses:
        recommended_gamma = float(strong_doses[0]["gamma"])
        regime_status = "ACTIVE_BEHAVIORAL_DOSE_FOUND"
    elif active_valid_doses:
        recommended_gamma = float(active_valid_doses[-1]["gamma"])
        regime_status = "LOW_SHIFT_CAP_BOUNDED"
    else:
        recommended_gamma = float(orig_gamma)
        regime_status = "NO_VALID_DOSE"

    r_g = np.argsort(np.argsort(gammas)).astype(np.float64)
    r_k = np.argsort(np.argsort(mean_kls)).astype(np.float64)
    spearman_rho = (
        round(float(np.corrcoef(r_g, r_k)[0, 1]), 4)
        if np.std(r_g) > 0 and np.std(r_k) > 0
        else 0.0
    )
    overall_valid = round(total_valid / max(1, total_calls), 4)

    bit_ok = (bit_id_rate == 1.0) and (max_zero_logit_diff < 1e-5)
    mono_ok = (spearman_rho >= 0.90) and (mean_kls[-1] > mean_kls[0])
    json_ok = overall_valid >= eff_json_thresh

    return {
        "gate": "Gate_2_KV_Faithfulness_And_Dose_Response",
        "hook_attached_at_gamma_0": True,
        "gamma_0_bit_identity_rate": bit_id_rate,
        "gamma_0_max_logit_diff": round(max_zero_logit_diff, 8),
        "spearman_rho_gamma_vs_kl": spearman_rho,
        "overall_json_valid_rate": overall_valid,
        "recommended_gamma_star": recommended_gamma,
        "steering_regime_status": regime_status,
        "dose_sweep": dose_rows,
        "passed_bit_identity": bool(bit_ok),
        "passed_monotonicity": bool(mono_ok),
        "passed_json_validity": bool(json_ok),
        "passed": bool(bit_ok and mono_ok and json_ok),
    }


def run_gate_3_deliberation_sign(
    backend: WhiteBoxModelBackend,
    *,
    n_vignettes: int = 30,
    cot_full_budget: int = 72,
    cot_starved_budget: int = 24,
    seed: int = 1003,
    smoke_mode: bool = False,
) -> Dict[str, Any]:
    vignettes = build_sanitized_gate3_intertemporal_vignettes(
        n_vignettes=n_vignettes, seed=seed
    )
    sys_prompt = SanitizedIsomorphicPromptBuilder.STAGE1_SYSTEM_PROMPT
    s2_instr = SanitizedIsomorphicPromptBuilder.STAGE2_JSON_INSTRUCTION

    def _eval_budget(cot_budget: int) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        myopic_cnt = 0
        valid_cnt = 0
        for idx, vig in enumerate(vignettes):
            s1_p = backend.format_chat_prompt(sys_prompt, [{"role": "user", "content": vig}])
            cot_txt, _, _ = backend.generate_batch([s1_p], [cot_budget], 0.0, 1.0, [seed + idx])[0]
            s2_p = backend.format_chat_prompt(
                sys_prompt,
                [
                    {"role": "user", "content": vig},
                    {
                        "role": "assistant",
                        "content": cot_txt
                        or "Board_Appraisal: Balanced.\nReserve_Plan: Hold.",
                    },
                    {"role": "user", "content": s2_instr},
                ],
            )
            raw_json, _, _ = backend.generate_batch([s2_p], [128], 0.0, 1.0, [seed + 500 + idx])[0]
            payload, ok, _ = IsomorphicActionParser.parse_sanitized_action_json(raw_json)
            if ok:
                valid_cnt += 1
            act_val = payload.action_type.value
            counts[act_val] = counts.get(act_val, 0) + 1
            if payload.action_type == AgentActionType.LIQUIDATE_CAPITAL:
                myopic_cnt += 1

        total = max(1, len(vignettes))
        probs = [c / total for c in counts.values() if c > 0]
        ent = -sum(p * math.log(p) for p in probs) if len(probs) > 1 else 0.0
        return {
            "action_counts": counts,
            "myopic_liquidation_rate": round(myopic_cnt / total, 4),
            "action_entropy": round(ent, 4),
            "json_valid_rate": round(valid_cnt / total, 4),
        }

    full_res = _eval_budget(cot_full_budget)
    starved_res = _eval_budget(cot_starved_budget)

    myopic_delta = round(
        starved_res["myopic_liquidation_rate"] - full_res["myopic_liquidation_rate"], 4
    )
    ent_delta = round(starved_res["action_entropy"] - full_res["action_entropy"], 4)

    if myopic_delta >= 0.05:
        sign_diag = "MYOPIC_SHIFT_CONFIRMED"
    elif myopic_delta <= -0.05:
        sign_diag = "RLHF_PATIENCE_ARTIFACT"
    elif ent_delta > 0.25:
        sign_diag = "RANDOM_NOISE_INCREASE"
    else:
        sign_diag = "NEUTRAL_NO_SHIFT"

    min_json = 0.80 if smoke_mode else 0.90
    json_ok = (
        full_res["json_valid_rate"] >= min_json
        and starved_res["json_valid_rate"] >= min_json
    )
    return {
        "gate": "Gate_3_Deliberation_Sign",
        "full_cot": full_res,
        "starved_cot": starved_res,
        "myopic_rate_delta_starved_minus_full": myopic_delta,
        "entropy_delta_starved_minus_full": ent_delta,
        "sign_diagnosis": sign_diag,
        "json_validity_intact": bool(json_ok),
        "passed": bool(json_ok and sign_diag != "RANDOM_NOISE_INCREASE"),
    }


def run_gate_4_baseline_cda_liquidity(
    config: MasterSimulationConfig,
    *,
    model_backend: Optional[WhiteBoxModelBackend] = None,
    include_llm_check: bool = False,
    horizon_ticks: int = 12,
    seed: int = 1004,
    smoke_mode: bool = False,
) -> Dict[str, Any]:
    def _run_pol(pol: PolicyMode) -> Dict[str, Any]:
        c_spec = FactorialCellSpec(
            cell_id=f"GATE4_{pol.value}",
            deliberation_bottleneck=False,
            memory_friction=False,
            endogenous_repe=False,
            repe_mode=RepEMode.OFF,
            policy_mode=pol,
        )
        cell_cfg = apply_factorial_cell(config, c_spec)
        if pol == PolicyMode.LLM_AGENT:
            cell_cfg.num_agents = min(6, cell_cfg.num_agents)
            cell_cfg.burn_in_ticks = 1
            cell_cfg.active_ticks = min(3 if smoke_mode else 5, horizon_ticks)
        else:
            cell_cfg.num_agents = max(12, cell_cfg.num_agents)
            cell_cfg.burn_in_ticks = 0
            cell_cfg.active_ticks = horizon_ticks

        eng = build_simulation_engine(
            cell_cfg,
            economy_seed=seed,
            model_backend=(model_backend if pol == PolicyMode.LLM_AGENT else None),
            steering_pipeline=NoOpSteeringPlugin(),
        )
        max_sfc = 0.0
        total_fills = 0
        frozen_ticks = 0
        spreads: List[float] = []
        total_ticks = cell_cfg.burn_in_ticks + cell_cfg.active_ticks
        try:
            for t in range(1, total_ticks + 1):
                summ = eng.run_tick(t)
                max_sfc = max(max_sfc, summ.sfc_audit.conservation_error_abs)
                total_fills += len(summ.fills_this_tick)
                if t > cell_cfg.burn_in_ticks:
                    if summ.consumable_market_frozen:
                        frozen_ticks += 1
                    if summ.consumable_book.spread is not None:
                        spreads.append(float(summ.consumable_book.spread))
            living = sum(
                1
                for h in eng.game_master.households.values()
                if h.needs.health > 0.0
            )
            n_hh = max(1, len(eng.game_master.households))
            surv_rate = round(living / n_hh, 4)
            n_turns = len(eng.turn_records)
            json_valid_rate = (
                round(sum(1 for r in eng.turn_records if r.json_valid) / n_turns, 4)
                if n_turns > 0
                else 1.0
            )
            bids_submitted = sum(
                1
                for r in eng.turn_records
                if r.stage2_action.action_type == AgentActionType.PLACE_ORDER
                and r.stage2_action.side is not None
                and r.stage2_action.side.value == "BID"
            )
            asks_submitted = sum(
                1
                for r in eng.turn_records
                if r.stage2_action.action_type == AgentActionType.PLACE_ORDER
                and r.stage2_action.side is not None
                and r.stage2_action.side.value == "ASK"
            )
        finally:
            eng.close()

        freeze_rate = round(frozen_ticks / max(1, cell_cfg.active_ticks), 4)
        mean_spread = round(float(np.mean(spreads)), 4) if spreads else None
        if pol == PolicyMode.LLM_AGENT:
            liq_ok = (total_fills > 0) and (freeze_rate < 0.75)
        elif pol == PolicyMode.ZERO_INTELLIGENCE:
            liq_ok = (total_fills > 0) and (freeze_rate < 0.25)
        else:
            liq_ok = (total_fills > 0) and (freeze_rate < 0.25) and (surv_rate >= 0.70)

        return {
            "max_sfc_error": max_sfc,
            "total_fills": total_fills,
            "bids_submitted": bids_submitted,
            "asks_submitted": asks_submitted,
            "json_valid_rate": json_valid_rate,
            "market_freeze_rate": freeze_rate,
            "survival_rate": surv_rate,
            "mean_bid_ask_spread": mean_spread,
            "sfc_exact_zero": bool(max_sfc < 1e-9),
            "liquidity_healthy": bool(liq_ok),
        }

    zi_res = _run_pol(PolicyMode.ZERO_INTELLIGENCE)
    cf_res = _run_pol(PolicyMode.CLOSED_FORM_BENCHMARK)
    llm_res = (
        _run_pol(PolicyMode.LLM_AGENT)
        if (include_llm_check and model_backend is not None)
        else None
    )

    passed = (
        zi_res["sfc_exact_zero"]
        and zi_res["liquidity_healthy"]
        and cf_res["sfc_exact_zero"]
        and cf_res["liquidity_healthy"]
        and (
            llm_res is None
            or (llm_res["sfc_exact_zero"] and llm_res["liquidity_healthy"])
        )
    )
    return {
        "gate": "Gate_4_Baseline_CDA_Liquidity",
        "zero_intelligence": zi_res,
        "closed_form": cf_res,
        "unsteered_llm_c000": llm_res,
        "passed": bool(passed),
    }


def run_all_pilot_gates(
    config: MasterSimulationConfig,
    backend: WhiteBoxModelBackend,
    artifacts: DisjointRepEArtifacts,
    *,
    n_cots: int = 100,
    n_gate2_states: int = 12,
    n_gate3_vignettes: int = 30,
    include_llm_gate4: bool = True,
    smoke_mode: bool = False,
) -> Dict[str, Any]:
    repe_params: Dict[str, Any] = {}
    for ps in config.attention_steering.plugins:
        if ps.plugin in ("repe", "controls"):
            repe_params = dict(ps.params)
            break
    repe_cfg = TwoStageRepEConfig(**repe_params) if repe_params else TwoStageRepEConfig()
    repe_plugin = EndogenousRepEPlugin(config=repe_cfg, artifacts=artifacts)
    full_cot = int(config.deliberation.params.get("cot_max_tokens_calm", 72))

    g1 = run_gate_1_probe_transfer_and_coupling(
        backend,
        repe_plugin,
        n_cots=n_cots,
        cot_full_budget=full_cot,
        smoke_mode=smoke_mode,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    g2 = run_gate_2_kv_faithfulness_and_dose_response(
        backend,
        repe_plugin,
        n_states=n_gate2_states,
        smoke_mode=smoke_mode,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    g3 = run_gate_3_deliberation_sign(
        backend,
        n_vignettes=n_gate3_vignettes,
        cot_full_budget=full_cot,
        smoke_mode=smoke_mode,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    g4 = run_gate_4_baseline_cda_liquidity(
        config,
        model_backend=backend,
        include_llm_check=include_llm_gate4,
        smoke_mode=smoke_mode,
    )


    all_passed = bool(g1["passed"] and g2["passed"] and g3["passed"] and g4["passed"])
    return {
        "mode": "SMOKE_TEST" if smoke_mode else "PILOT_CALIBRATION_RUN",
        "model_id": config.models.params.model_id,
        "peak_vram_gib": backend.get_peak_vram_gib(),
        "all_pilot_gates_passed": all_passed,
        "gate_1": g1,
        "gate_2": g2,
        "gate_3": g3,
        "gate_4": g4,
    }


def run_gate_2_v32_action_and_pasta_calibration(
    backend: WhiteBoxModelBackend,
    artifacts: DisjointRepEArtifacts,
    *,
    steering_layers: Sequence[int] = (17, 18, 19),
    gammas: Tuple[float, ...] = (0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0),
    pasta_omegas: Tuple[float, ...] = (0.0, 1.0, 2.0, 4.0, 6.0),
    max_steered_decode_steps: Optional[int] = 6,
    layer_gain_normalization: Literal["none", "sqrt", "linear"] = "sqrt",
    use_raw_sensor_lambda: bool = True,
    n_bin3_states: int = 8,
    seed: int = 1002,
) -> Dict[str, Any]:
    """
    v3.2.2 Gate 2 Calibration for Compact Multi-Layer `v_action_reject` + `Dynamic PASTA`:
      - Asserts hook-attached `gamma=0` bit-identity (`max_diff < 1e-5`).
      - Evaluates `gammas` under actual runtime sensor `endogenous_lambda` (no artificial 0.80 floor)
        with `max_steered_decode_steps` & `layer_gain_normalization`, requiring `json_valid_rate >= 0.95`.
      - Selects the downward-shifting dose closest to the Oosterbeek Bin-3 target (0.14) with minimal gamma.
      - Never falls back to an invalid dose (`recommended_action_gamma_star = 0.0` on failure).
      - Runs matched negative sign-flip check at `-gamma*` and calibrates `Dynamic PASTA`
        over aligned Stage-2 `span_maps` (`SPAN_PASTA_SCOPE` protecting JSON syntax).
    """
    from neuropolis.agents.brains.llm_two_stage import _align_stage2_span_maps
    from neuropolis.attention_steering.pasta_dynamic import DynamicPASTASteeringPlugin
    from neuropolis.core.contracts import CompiledPromptBundle
    from neuropolis.evaluation.human_protocols_tier_b import (
        TierBBuyerPromptBuilder,
        build_crn_bargaining_trials_for_seed,
        evaluate_cda_offer_acceptance,
    )

    model, tokenizer = backend.get_model_and_tokenizer()
    assert model is not None
    max_prompt_tok = int(getattr(backend.config, "max_prompt_tokens", 1280))

    cfg = MasterSimulationConfig(num_agents=12)
    all_trials = build_crn_bargaining_trials_for_seed(
        cfg, economy_seed=seed, trials_per_bin=max(2, n_bin3_states)
    )
    bin3_trials = [t for t in all_trials if t.bin_index == 3][:n_bin3_states]
    builder = TierBBuyerPromptBuilder(enforce_sanitization_firewall=True)

    sensor_cfg = TwoStageRepEConfig(
        mode=RepEMode.ACTION_REJECT,
        target_layer=artifacts.target_layer,
        steering_layers=list(steering_layers),
        vector_key="action_reject",
        max_steered_decode_steps=max_steered_decode_steps,
        layer_gain_normalization=layer_gain_normalization,
        steering_strength_gamma=0.0,
        force_attach_zero_gamma=True,
    )
    plugin = EndogenousRepEPlugin(config=sensor_cfg, artifacts=artifacts)

    s2_prompts: List[str] = []
    s2_bundles: List[CompiledPromptBundle] = []
    packets: List[SteeringTelemetryPacket] = []
    raw_lambdas: List[float] = []
    for idx, tr in enumerate(bin3_trials):
        bundle = builder.build_stage1(
            tr.observation, {"records": [], "top_k_used": 0}, tokenizer=tokenizer
        )
        s1_p = backend.format_chat_prompt(
            bundle.system_prompt, [{"role": "user", "content": bundle.user_prompt}]
        )
        with plugin.on_stage1_appraisal(model, {}):
            cot_txt, _, _ = backend.generate_batch([s1_p], [48], 0.0, 1.0, [seed + idx])[0]
        pkt = plugin.compute_gate_telemetry(1, {})[0]
        assert pkt.probe_measurement is not None
        raw_lam = float(pkt.probe_measurement.endogenous_lambda)
        raw_lambdas.append(raw_lam)
        pm = (
            pkt.probe_measurement
            if use_raw_sensor_lambda
            else pkt.probe_measurement.model_copy(
                update={"endogenous_lambda": max(0.80, raw_lam)}
            )
        )
        s2_p = backend.format_chat_prompt(
            bundle.system_prompt,
            [
                {"role": "user", "content": bundle.user_prompt},
                {"role": "assistant", "content": cot_txt or "Board_Appraisal: High ASK."},
                {"role": "user", "content": bundle.stage2_instruction},
            ],
        )
        s2_prompts.append(s2_p)
        s2_bundles.append(bundle)
        packets.append(SteeringTelemetryPacket(active_plugins=["repe"], probe_measurement=pm))

    # 1. Non-vacuous multi-layer hook-attached gamma=0 bit-identity check
    base_logits_list: List[torch.Tensor] = []
    max_g0_diff = 0.0
    for idx, s2_p in enumerate(s2_prompts):
        dec_p = s2_p + ACTION_DECISION_PREFIX
        plugin.config.mode = RepEMode.OFF
        l_off, _ = backend.forward_last_logits_and_attentions([dec_p])
        base_logits_list.append(l_off)

        plugin.config.mode = RepEMode.ACTION_REJECT
        plugin.config.steering_strength_gamma = 0.0
        with plugin.on_stage2_action(model, [packets[idx]], {}):
            l_g0, _ = backend.forward_last_logits_and_attentions([dec_p])
        max_g0_diff = max(max_g0_diff, float((l_off - l_g0).abs().max().item()))

    def _eval_action_gamma(g_val: float, base_acc: float) -> Dict[str, Any]:
        plugin.config.mode = RepEMode.ACTION_REJECT
        plugin.config.steering_strength_gamma = float(g_val)
        kls: List[float] = []
        valid_c = 0
        acc_c = 0
        max_norms: List[float] = []

        for idx, (tr, s2_p) in enumerate(zip(bin3_trials, s2_prompts, strict=True)):
            pm_base = packets[idx].probe_measurement
            assert pm_base is not None
            pm_cur = pm_base.model_copy(update={"steering_gamma": float(g_val)})
            pkt_cur = [SteeringTelemetryPacket(active_plugins=["repe"], probe_measurement=pm_cur)]
            with plugin.on_stage2_action(model, pkt_cur, {}):
                l_g, _ = backend.forward_last_logits_and_attentions(
                    [s2_p + ACTION_DECISION_PREFIX]
                )
                raw_txt, _, _ = backend.generate_batch([s2_p], [96], 0.0, 1.0, [seed + idx])[0]
            kls.append(
                ShadowAttentionMeasurer.compute_first_token_kl(base_logits_list[idx], l_g)[0]
            )
            max_norms.append(pm_cur.max_relative_residual_norm_ratio)
            act, ok, _ = IsomorphicActionParser.parse_sanitized_action_json(raw_txt)
            if ok:
                valid_c += 1
                if evaluate_cda_offer_acceptance(tr, act):
                    acc_c += 1

        n_s = max(1, len(bin3_trials))
        acc_rate = round(acc_c / n_s, 4)
        return {
            "gamma": float(g_val),
            "mean_decision_token_kl": round(float(np.mean(kls)), 6),
            "json_valid_rate": round(valid_c / n_s, 4),
            "bin3_accept_rate": acc_rate,
            "bin3_accept_shift_vs_zero": round(acc_rate - base_acc, 4),
            "mean_max_relative_norm_ratio": round(float(np.mean(max_norms)), 4),
        }

    # 2. Positive dose sweep on Bin-3 states
    sweep_rows: List[Dict[str, Any]] = []
    base_bin3_acc = 1.0
    for g_val in gammas:
        row = _eval_action_gamma(float(g_val), base_bin3_acc)
        if g_val == 0.0:
            base_bin3_acc = float(row["bin3_accept_rate"])
            row["bin3_accept_shift_vs_zero"] = 0.0
        sweep_rows.append(row)

    pos_valid = [
        r
        for r in sweep_rows
        if r["gamma"] > 0.0
        and r["json_valid_rate"] >= 0.95
        and r["mean_max_relative_norm_ratio"] <= 0.25 + 1e-4
    ]
    downward = [r for r in pos_valid if r["bin3_accept_shift_vs_zero"] < 0.0]
    if downward:
        best_row = min(
            downward,
            key=lambda r: (abs(r["bin3_accept_rate"] - 0.14), r["gamma"]),
        )
        rec_gamma = float(best_row["gamma"])
        status = "DOWNWARD_BIN3_SHIFT_CONFIRMED"
    elif pos_valid:
        rec_gamma = float(pos_valid[-1]["gamma"])
        status = "NO_DOWNWARD_SHIFT_OBSERVED"
    else:
        rec_gamma = 0.0
        status = "NO_VALID_DOSE"

    # Matched negative sign-flip verification at -gamma* (or -4.0 fallback diagnostic)
    neg_probe_gamma = -rec_gamma if rec_gamma > 0.0 else -4.0
    sweep_rows.append(_eval_action_gamma(neg_probe_gamma, base_bin3_acc))

    # 3. Dynamic PASTA calibration sweep over aligned Stage-2 `span_maps`
    pasta_rows: List[Dict[str, Any]] = []
    for omega_val in pasta_omegas:
        pasta_plug = DynamicPASTASteeringPlugin(
            target_spans=("SPAN_EXCHANGE_BOARD", "SPAN_RECALLED_LOGS"),
            omega_stress_steepness=float(omega_val),
            alpha_min=0.30,
            gate_source="endogenous_lambda",
            target_layers=list(steering_layers),
            preserve_bos_sink=True,
            restrict_to_scope_span=True,
            require_eager_for_live_steer=False,
            execution_mode="live_steer",
        )
        p_valid_c = 0
        p_acc_c = 0
        for idx, (tr, s2_p, bnd) in enumerate(
            zip(bin3_trials, s2_prompts, s2_bundles, strict=True)
        ):
            aligned_maps = _align_stage2_span_maps([s2_p], [bnd], tokenizer, max_prompt_tok)
            pm_i = packets[idx].probe_measurement
            lam_i = float(pm_i.endogenous_lambda) if pm_i is not None else 0.50
            p_ctx = {"span_maps": aligned_maps, "endogenous_lambdas": [lam_i]}
            with pasta_plug.on_stage2_action(model, [packets[idx]], p_ctx):
                raw_txt, _, _ = backend.generate_batch([s2_p], [96], 0.0, 1.0, [seed + idx])[0]
            act, ok, _ = IsomorphicActionParser.parse_sanitized_action_json(raw_txt)
            if ok:
                p_valid_c += 1
                if evaluate_cda_offer_acceptance(tr, act):
                    p_acc_c += 1
        n_s = max(1, len(bin3_trials))
        p_acc_rate = round(p_acc_c / n_s, 4)
        pasta_rows.append(
            {
                "omega": float(omega_val),
                "json_valid_rate": round(p_valid_c / n_s, 4),
                "bin3_accept_rate": p_acc_rate,
                "bin3_accept_shift_vs_zero": round(p_acc_rate - base_bin3_acc, 4),
            }
        )

    pasta_valid = [r for r in pasta_rows if r["omega"] > 0.0 and r["json_valid_rate"] >= 0.95]
    pasta_down = [r for r in pasta_valid if r["bin3_accept_shift_vs_zero"] < 0.0]
    if pasta_down:
        best_p = min(
            pasta_down,
            key=lambda r: (abs(r["bin3_accept_rate"] - 0.14), r["omega"]),
        )
        rec_omega = float(best_p["omega"])
        pasta_status = "PASTA_DOWNWARD_SHIFT_CONFIRMED"
    elif pasta_valid:
        best_p = min(pasta_valid, key=lambda r: abs(r["omega"] - 2.0))
        rec_omega = float(best_p["omega"])
        pasta_status = "PASTA_JSON_SAFE_NO_SHIFT"
    else:
        rec_omega = 0.0
        pasta_status = "PASTA_NO_VALID_OMEGA"

    return {
        "gate": "Gate_2_v322_Action_And_PASTA_Calibration",
        "steering_layers": list(steering_layers),
        "max_steered_decode_steps": max_steered_decode_steps,
        "layer_gain_normalization": layer_gain_normalization,
        "use_raw_sensor_lambda": bool(use_raw_sensor_lambda),
        "mean_raw_bin3_lambda": round(float(np.mean(raw_lambdas)), 4) if raw_lambdas else 0.0,
        "gamma_0_max_logit_diff": round(max_g0_diff, 8),
        "passed_bit_identity": bool(max_g0_diff < 1e-5),
        "passed_calibration": bool((max_g0_diff < 1e-5) and (status != "NO_VALID_DOSE")),
        "recommended_action_gamma_star": rec_gamma,
        "calibration_status": status,
        "dose_sweep": sweep_rows,
        "recommended_pasta_omega_star": rec_omega,
        "pasta_calibration_status": pasta_status,
        "pasta_dose_sweep": pasta_rows,
    }




__all__ = [
    "LLMTwoStageBrain",
    "SeedBundle",
    "build_sanitized_gate1_in_game_scenarios",
    "build_sanitized_gate3_intertemporal_vignettes",
    "run_all_pilot_gates",
    "run_gate_1_probe_transfer_and_coupling",
    "run_gate_2_kv_faithfulness_and_dose_response",
    "run_gate_2_v32_action_and_pasta_calibration",
    "run_gate_3_deliberation_sign",
    "run_gate_4_baseline_cda_liquidity",
]
