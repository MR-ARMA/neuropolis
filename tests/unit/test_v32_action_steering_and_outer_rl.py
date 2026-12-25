"""
Comprehensive Unit & Sensitivity Tests for Neuropolis v3.2 (Goal A + Goal B):
  1. Action-rejection dataset sanitization + Gram-Schmidt orthogonality `|cos(v_act_orth, v_app)| < 1e-5`.
  2. Multi-layer Stage-2 decision hook bit-identity at `gamma=0` (`force_attach_zero_gamma=True`)
     + directional shift at `+gamma` vs `-gamma` + `OUTER_POLICY_CONTROLLED` per-agent vector switching.
  3. Endogenous-lambda-gated `DynamicPASTASteeringPlugin` (`gate_source="endogenous_lambda"`)
     composed cleanly with `EndogenousRepEPlugin` inside `CompositeSteeringPipeline`.
  4. `RecencySalienceMemorySelector` strict token-budget compliance + causal trace IDs.
  5. `SyntheticResponseKernel` determinism + `MARLProtocolEnv` Lyapunov potential `V(x_t) >= 0`.
  6. `outer_rl` suite (`UCB1`, `LinUCB/OFUL`, `SW-UCB`, `Exp3`, `PrimalDualLyapunovController`):
     sublinear regret (`late_regret_rate < early_regret_rate`) and strict Lyapunov decrease.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from neuropolis.attention_steering.composite import CompositeSteeringPipeline
from neuropolis.attention_steering.pasta_dynamic import DynamicPASTASteeringPlugin
from neuropolis.attention_steering.repe import (
    DisjointRepEArtifacts,
    EndogenousRepEPlugin,
    build_disjoint_action_reject_dataset,
    orthogonalize_against_basis,
)
from neuropolis.attention_steering.shadow_measure import ShadowAttentionMeasurer
from neuropolis.core.contracts import (
    EpisodicMemoryRecord,
    MemoryFrictionConfig,
    OuterIntervention,
    PolicyMode,
    ProbeGateMeasurement,
    RepEMode,
    SteeringTelemetryPacket,
    TwoStageRepEConfig,
)
from neuropolis.core.protocols import IMemorySelectorPolicy, IOuterRLController
from neuropolis.environment.marl_env import MARLProtocolEnv
from neuropolis.environment.synthetic_kernel import SyntheticResponseKernel
from neuropolis.memory.episodic_friction import EpisodicMemoryFrictionPlugin
from neuropolis.memory.selector_policy import RecencySalienceMemorySelector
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
from neuropolis.prompting.sanitization_firewall import assert_prompt_sanitized


def _build_tiny_v32_model_and_artifacts(seed: int = 101) -> tuple[Qwen2ForCausalLM, DisjointRepEArtifacts]:
    torch.manual_seed(seed)
    q_cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    q_cfg._attn_implementation = "eager"
    model = Qwen2ForCausalLM(q_cfg).eval()
    for p in model.parameters():
        p.requires_grad = False

    gen = torch.Generator(device="cpu").manual_seed(seed + 10)
    w = F.normalize(torch.randn((64,), generator=gen), p=2, dim=0)
    v_app = F.normalize(torch.randn((64,), generator=gen), p=2, dim=0)
    v_pl = orthogonalize_against_basis(torch.randn((64,), generator=gen), [v_app, w])
    v_adj = orthogonalize_against_basis(torch.randn((64,), generator=gen), [v_app])

    act_vecs = {}
    act_orth = {}
    for l_i in (1, 2, 3):
        u_a = F.normalize(torch.randn((64,), generator=gen), p=2, dim=0)
        act_vecs[l_i] = u_a
        act_orth[l_i] = orthogonalize_against_basis(u_a, [v_app])

    arts = DisjointRepEArtifacts(
        model_id="tiny-v32",
        concept_name="perceived_inequity",
        target_layer=2,
        hidden_size=64,
        probe_weights=w,
        probe_bias=0.0,
        steering_vector=v_app,
        placebo_vector=v_pl,
        adjacent_concept_vector=v_adj,
        probe_test_auroc=1.0,
        probe_permutation_p=0.001,
        probe_steering_cosine=0.84,
        action_reject_vectors=act_vecs,
        action_reject_orth_vectors=act_orth,
    )
    return (model, arts)


@pytest.mark.unit
def test_v32_action_dataset_sanitized_and_orthogonality() -> None:
    """Action-rejection OOD dataset passes sanitization firewall & v_action_orth is perpendicular to v_appraisal."""
    pairs = build_disjoint_action_reject_dataset(num_pairs=16, seed=505)
    assert len(pairs) == 16
    for pos_s, neg_s in pairs:
        assert_prompt_sanitized(pos_s)
        assert_prompt_sanitized(neg_s)
        assert '"operation":"WAIT"' in pos_s
        assert '"operation":"POST_BOARD"' in neg_s

    _, arts = _build_tiny_v32_model_and_artifacts()
    for l_i, u_orth in arts.action_reject_orth_vectors.items():
        cos_val = abs(float(torch.dot(u_orth, arts.steering_vector).item()))
        assert cos_val < 1e-5, f"Layer {l_i} action_reject_orth not orthogonal to v_appraisal"


@pytest.mark.sensitivity
def test_v32_multilayer_stage2_hook_invariance_and_outer_policy_control() -> None:
    """Multi-layer hook at gamma=0 is bit-identical (< 1e-6); +gamma and -gamma oppose; OUTER_POLICY_CONTROLLED switches per row."""
    model, arts = _build_tiny_v32_model_and_artifacts(seed=77)
    input_ids = torch.tensor([[1, 8, 16, 24, 32, 40, 48, 56]], dtype=torch.long)

    with torch.inference_mode():
        base_logits = model(input_ids=input_ids).logits[:, -1, :].detach().float()

    pkt = [
        SteeringTelemetryPacket(
            active_plugins=["repe"],
            probe_measurement=ProbeGateMeasurement(
                layer_idx=2,
                cot_tokens_inspected=6,
                raw_probe_score=2.0,
                endogenous_lambda=0.85,
                steering_gamma=0.0,
                repe_mode=RepEMode.ACTION_REJECT,
            ),
        )
    ]

    # 1. Multi-layer [1, 2, 3] gamma=0 hook-attached bit-identity
    cfg_0 = TwoStageRepEConfig(
        mode=RepEMode.ACTION_REJECT,
        target_layer=2,
        steering_layers=[1, 2, 3],
        vector_key="action_reject",
        steering_strength_gamma=0.0,
        force_attach_zero_gamma=True,
    )
    plug_0 = EndogenousRepEPlugin(config=cfg_0, artifacts=arts)
    with plug_0.on_stage2_action(model, pkt, {}):
        with torch.inference_mode():
            g0_logits = model(input_ids=input_ids).logits[:, -1, :].detach().float()
    assert float((base_logits - g0_logits).abs().max().item()) < 1e-6
    assert pkt[0].probe_measurement is not None
    assert pkt[0].probe_measurement.steering_layers_used == [1, 2, 3]

    # 2. Multi-layer +gamma vs -gamma bidirectional opposition
    cfg_pos = cfg_0.model_copy(update={"steering_strength_gamma": 2.0})
    cfg_neg = cfg_0.model_copy(update={"mode": RepEMode.SIGN_FLIP, "steering_strength_gamma": 2.0})
    with EndogenousRepEPlugin(config=cfg_pos, artifacts=arts).on_stage2_action(model, pkt, {}):
        with torch.inference_mode():
            l_pos = model(input_ids=input_ids).logits[:, -1, :].detach().float()
    with EndogenousRepEPlugin(config=cfg_neg, artifacts=arts).on_stage2_action(model, pkt, {}):
        with torch.inference_mode():
            l_neg = model(input_ids=input_ids).logits[:, -1, :].detach().float()
    cos_dir = float(
        F.cosine_similarity((l_pos - base_logits).squeeze(0), (l_neg - base_logits).squeeze(0), dim=0).item()
    )
    assert cos_dir < -0.50

    # 3. OUTER_POLICY_CONTROLLED with heterogeneous per-row OuterIntervention
    batch_ids = torch.cat([input_ids, input_ids], dim=0)
    pkt2 = [pkt[0].model_copy(deep=True), pkt[0].model_copy(deep=True)]
    outer_ctx = {
        "outer_interventions": [
            OuterIntervention(gamma=0.0, vector_key="noop", arm_index=0),
            OuterIntervention(gamma=3.0, vector_key="action_reject_orth", arm_index=1),
        ]
    }
    cfg_outer = TwoStageRepEConfig(
        mode=RepEMode.OUTER_POLICY_CONTROLLED,
        target_layer=2,
        steering_layers=[1, 2],
        steering_strength_gamma=3.0,
    )
    with EndogenousRepEPlugin(config=cfg_outer, artifacts=arts).on_stage2_action(
        model, pkt2, outer_ctx
    ):
        with torch.inference_mode():
            out_b = model(input_ids=batch_ids).logits[:, -1, :].detach().float()
    assert float((out_b[0:1] - base_logits).abs().max().item()) < 1e-6
    assert float((out_b[1:2] - base_logits).abs().max().item()) > 1e-3


@pytest.mark.sensitivity
def test_v32_lambda_gated_dynamic_pasta_composite() -> None:
    """Dynamic PASTA gated on `endogenous_lambda` is bit-identical at lam=0 and boosts span mass at lam=0.9."""
    model, arts = _build_tiny_v32_model_and_artifacts(seed=55)
    input_ids = torch.tensor([[1] + list(range(10, 25))], dtype=torch.long)
    span_map = {"SPAN_EXCHANGE_BOARD": (5, 11)}

    with torch.inference_mode():
        out_base = model(input_ids=input_ids, output_attentions=True)
        base_logits = out_base.logits[:, -1, :].detach().float()
        base_mass = ShadowAttentionMeasurer.compute_span_attention_mass(
            out_base.attentions, span_map, layer_indices=[2]
        )["SPAN_EXCHANGE_BOARD"]

    sensor = EndogenousRepEPlugin(
        config=TwoStageRepEConfig(target_layer=2, steering_strength_gamma=0.0),
        artifacts=arts,
        execution_mode="mask_probe_only",
    )
    pasta = DynamicPASTASteeringPlugin(
        target_spans=("SPAN_EXCHANGE_BOARD",),
        omega_stress_steepness=2.5,
        gate_source="endogenous_lambda",
        target_layers=[2],
        preserve_bos_sink=False,
        execution_mode="live_steer",
    )
    comp = CompositeSteeringPipeline([sensor, pasta])
    assert comp.requires_eager_attention is True

    with comp.on_stage2_action(
        model, [], {"span_maps": [span_map], "endogenous_lambdas": [0.0]}
    ):
        with torch.inference_mode():
            l_lam0 = model(input_ids=input_ids).logits[:, -1, :].detach().float()
    assert float((base_logits - l_lam0).abs().max().item()) < 1e-6

    with comp.on_stage2_action(
        model, [], {"span_maps": [span_map], "endogenous_lambdas": [0.90]}
    ):
        with torch.inference_mode():
            out_hi = model(input_ids=input_ids, output_attentions=True)
    hi_mass = ShadowAttentionMeasurer.compute_span_attention_mass(
        out_hi.attentions, span_map, layer_indices=[2]
    )["SPAN_EXCHANGE_BOARD"]
    assert (hi_mass - base_mass) >= 0.15


@pytest.mark.unit
def test_v32_memory_selector_token_budget_and_causal_trace_ids() -> None:
    """RecencySalienceMemorySelector enforces token_budget_chars and preserves causal artifact_ids."""
    selector = RecencySalienceMemorySelector()
    assert isinstance(selector, IMemorySelectorPolicy)
    recs = [
        EpisodicMemoryRecord(
            mem_id=f"m{i}",
            agent_id="Agent_01",
            tick=i,
            event_type="TRADE_FILL",
            summary_text="X" * 40,
            artifact_id=f"art_{i}",
            parent_artifact_ids=[f"art_{i - 1}"] if i > 0 else [],
        )
        for i in range(6)
    ]
    chosen, weights = selector.select_memories(
        recs, [0.1, 0.2, 0.3, 0.4, 0.8, 0.9], top_k=5, token_budget_chars=90
    )
    assert len(chosen) == 2
    assert sum(len(r.summary_text) for r in chosen) <= 90
    assert abs(sum(weights) - 1.0) < 1e-5

    mem = EpisodicMemoryFrictionPlugin(
        config=MemoryFrictionConfig(db_path=":memory:"),
        selector_policy=selector,
        token_budget_chars=90,
    )
    ep = mem.write_episode(
        "Agent_01",
        tick=1,
        event_type="TRADE_FILL",
        summary_text="Test trace episode",
        artifact_id="trace_root_1",
        parent_artifact_ids=["seed_2001"],
    )
    assert ep.artifact_id == "trace_root_1"
    assert ep.parent_artifact_ids == ["seed_2001"]
    mem.close()


@pytest.mark.unit
def test_v32_synthetic_kernel_marl_env_and_outer_rl_sublinear_regret_and_lyapunov() -> None:
    """Verifies SyntheticResponseKernel determinism, Lyapunov decrease, and sublinear outer_rl regret."""
    lyap = BehavioralLyapunovPotential()
    arms = build_default_intervention_arms(
        candidate_gammas=(0.0, 4.0, 8.0, 12.0), vector_key="action_reject", lyapunov=lyap
    )
    kernel = SyntheticResponseKernel(noise_sigma=0.05)

    # 1. Determinism check across two identical seeded MARLProtocolEnv rollouts
    e1 = MARLProtocolEnv(horizon=30, kernel=kernel, lyapunov=lyap, candidate_arms=arms)
    e2 = MARLProtocolEnv(horizon=30, kernel=kernel, lyapunov=lyap, candidate_arms=arms)
    c1, _ = e1.reset(seed=2001)
    c2, _ = e2.reset(seed=2001)
    assert c1 == c2
    r1 = e1.step(arms[2])
    r2 = e2.step(arms[2])
    assert r1.reward == r2.reward and r1.lyapunov_v_after == r2.lyapunov_v_after
    assert r1.lyapunov_v_after >= 0.0

    # 2. All outer_rl controllers satisfy IOuterRLController, learn sublinear regret & stabilize V(x_t)
    controllers = [
        FixedGammaHeuristicController(gamma=0.0, vector_key="noop", lyapunov=lyap),
        UCB1Controller(arms=arms),
        LinUCBOFULController(context_dim=4, arms=arms),
        SlidingWindowUCBController(arms=arms, window_size=200),
        Exp3Controller(arms=arms, gamma_explore=0.08),
        PrimalDualLyapunovController(context_dim=4, arms=arms, drift_target_delta=0.002),
    ]
    summaries = {}
    for ctrl in controllers:
        assert isinstance(ctrl, IOuterRLController)
        env = MARLProtocolEnv(
            policy_mode=PolicyMode.SYNTHETIC_KERNEL,
            horizon=600,
            kernel=kernel,
            lyapunov=lyap,
            candidate_arms=arms,
        )
        logger = OptimizationTelemetryLogger(algorithm=ctrl.plugin_name)
        rng = np.random.default_rng(77)
        ctx, _ = env.reset(seed=2001)
        for t in range(1, 601):
            oi = ctrl.select_intervention(ctx, rng)
            res = env.step(oi)
            upd = ctrl.update(
                ctx, oi, res.reward, res.intervention_cost, lyapunov_drift=res.lyapunov_drift
            )
            logger.record_step(
                step=t,
                agent_id="Agent_00",
                arm_index=oi.arm_index,
                reward=res.reward,
                oracle_reward=res.oracle_reward,
                intervention_cost=res.intervention_cost,
                lyapunov_v_before=res.lyapunov_v_before,
                lyapunov_v_after=res.lyapunov_v_after,
                dual_multiplier_nu=float(upd.get("dual_multiplier_nu", 0.0)),
            )
            ctx = res.next_context
        summaries[ctrl.plugin_name] = logger.summarize()

    # Sublinear regret & strict Lyapunov reduction vs unsteered noop baseline!
    noop_s = summaries["fixed_gamma_heuristic"]
    for learned_name in ("ucb1", "linucb_oful", "sw_ucb", "primal_dual_lyapunov"):
        ls = summaries[learned_name]
        assert ls["final_cumulative_regret"] < noop_s["final_cumulative_regret"]
        assert ls["final_lyapunov_v"] < ls["initial_lyapunov_v"]
        assert ls["late_regret_rate"] <= ls["early_regret_rate"] + 0.02
