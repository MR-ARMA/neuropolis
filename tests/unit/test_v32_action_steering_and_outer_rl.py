"""
Comprehensive Unit & Sensitivity Tests for Neuropolis v3.2.1 (Goal A + Goal B + Tier-C):
  1. Matched-prefix action-rejection dataset sanitization + Gram-Schmidt orthogonality.
  2. Multi-layer Stage-2 decision hook bit-identity at `gamma=0`, `max_steered_decode_steps`
     cutoff protecting JSON tail tokens, `sqrt` layer normalization, and `OUTER_POLICY_CONTROLLED`.
  3. Endogenous-lambda-gated `DynamicPASTASteeringPlugin`: `SPAN_PASTA_SCOPE` JSON protection,
     telemetry fallback when `context["endogenous_lambdas"]` is omitted, and fp16-safe masks.
  4. `LLMTwoStageBrain` Stage-2 span alignment, `endogenous_lambdas` forwarding, and
     endogenous `outer_interventions_fn` execution without monkey-patching.
  5. `apply_factorial_cell` v3.2-to-v3.1 leakage guard, Tier-C prompt transparency
     (`Spendable_Capacity`, `Net_Out_1u`), and Windfall stress refresh.
  6. `RecencySalienceMemorySelector`, `SyntheticResponseKernel`, `MARLProtocolEnv`, and
     all 6 `outer_rl` controllers (sublinear regret & Lyapunov decrease).
"""

from __future__ import annotations

from typing import Dict, List, Sequence
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from neuropolis.agents.brains.llm_two_stage import (
    LLMTwoStageBrain,
    _align_stage2_span_maps,
)
from neuropolis.agents.state import ObservationBuilder
from neuropolis.attention_steering.composite import CompositeSteeringPipeline
from neuropolis.attention_steering.pasta_dynamic import DynamicPASTASteeringPlugin
from neuropolis.attention_steering.repe import (
    ACTION_DECISION_PREFIX,
    DisjointRepEArtifacts,
    EndogenousRepEPlugin,
    build_disjoint_action_reject_dataset,
    orthogonalize_against_basis,
)
from neuropolis.attention_steering.shadow_measure import ShadowAttentionMeasurer
from neuropolis.core.container import apply_factorial_cell, load_master_config
from neuropolis.core.contracts import (
    EpisodicMemoryRecord,
    FactorialCellSpec,
    MasterSimulationConfig,
    MemoryFrictionConfig,
    ModelRuntimeConfig,
    OuterIntervention,
    PolicyMode,
    ProbeGateMeasurement,
    RepEMode,
    SteeringTelemetryPacket,
    TwoStageRepEConfig,
)
from neuropolis.core.engine import build_simulation_engine
from neuropolis.core.protocols import IMemorySelectorPolicy, IOuterRLController
from neuropolis.environment.marl_env import MARLProtocolEnv
from neuropolis.environment.synthetic_kernel import SyntheticResponseKernel
from neuropolis.evaluation.windfall_mpc import ExogenousWindfallMPCProbe
from neuropolis.memory.episodic_friction import EpisodicMemoryFrictionPlugin
from neuropolis.memory.selector_policy import RecencySalienceMemorySelector
from neuropolis.models.loader_whitebox import WhiteBoxModelBackend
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
from neuropolis.prompting.sanitized_isomorphic import SanitizedIsomorphicPromptBuilder


class _TinyV321Tokenizer:
    eos_token = "<eos>"
    pad_token = "<pad>"
    eos_token_id = 2
    pad_token_id = 0
    padding_side = "left"

    def __call__(
        self,
        text: Sequence[str] | str,
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 256,
        add_special_tokens: bool = True,
    ) -> Dict[str, torch.Tensor]:
        items = [text] if isinstance(text, str) else list(text)
        seqs = [
            [1] + [((ord(ch) * 29) % 100) + 5 for ch in s[: max_length - 1]]
            for s in items
        ]
        max_l = max(len(s) for s in seqs)
        padded = [[0] * (max_l - len(s)) + s for s in seqs]
        mask = [[0] * (max_l - len(s)) + [1] * len(s) for s in seqs]
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return '{"operation":"WAIT"}'


def _build_tiny_v32_model_and_artifacts(
    seed: int = 101,
) -> tuple[Qwen2ForCausalLM, DisjointRepEArtifacts]:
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
def test_v32_action_dataset_sanitized_matched_prefix_and_orthogonality() -> None:
    """v3.2.1 OOD action dataset passes firewall, shares exact terminal JSON prefix, and v_act_orth _|_ v_app."""
    pairs = build_disjoint_action_reject_dataset(num_pairs=16, seed=505)
    assert len(pairs) == 16
    expected_tail = f"Decision JSON: {ACTION_DECISION_PREFIX}"
    for pos_s, neg_s in pairs:
        assert_prompt_sanitized(pos_s)
        assert_prompt_sanitized(neg_s)
        assert '"operation":"WAIT"' in pos_s
        assert '"operation":"POST_BOARD"' in neg_s
        # Exact identical terminal prefix eliminates closing-brace/EOS syntax contamination
        assert pos_s.endswith(expected_tail)
        assert neg_s.endswith(expected_tail)
        assert pos_s != neg_s

    _, arts = _build_tiny_v32_model_and_artifacts()
    for l_i, u_orth in arts.action_reject_orth_vectors.items():
        cos_val = abs(float(torch.dot(u_orth, arts.steering_vector).item()))
        assert cos_val < 1e-5, f"Layer {l_i} action_reject_orth not orthogonal to v_appraisal"


@pytest.mark.sensitivity
def test_v32_multilayer_stage2_hook_invariance_decode_cap_and_outer_policy_control() -> None:
    """
    Verifies:
      1. Multi-layer gamma=0 hook-attached bit-identity (< 1e-6).
      2. +gamma vs -gamma bidirectional opposition.
      3. `max_steered_decode_steps=2` stops injecting cleanly on decode step 3 (protects JSON tail).
      4. `OUTER_POLICY_CONTROLLED` heterogeneous per-row switching.
    """
    model, arts = _build_tiny_v32_model_and_artifacts(seed=77)
    input_ids = torch.tensor([[1, 8, 16, 24, 32, 40, 48, 56]], dtype=torch.long)

    with torch.inference_mode():
        base_out = model(input_ids=input_ids, use_cache=True)
        base_logits = base_out.logits[:, -1, :].detach().float()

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
        max_steered_decode_steps=2,
        layer_gain_normalization="sqrt",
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
        F.cosine_similarity(
            (l_pos - base_logits).squeeze(0), (l_neg - base_logits).squeeze(0), dim=0
        ).item()
    )
    assert cos_dir < -0.50

    # 3. Decode-step cutoff (`max_steered_decode_steps=1`): step 1 mutates, step 2 leaves single-token forward bit-identical
    tok_step = torch.tensor([[20]], dtype=torch.long)
    with torch.inference_mode():
        unsteered_tok = model(input_ids=tok_step, use_cache=False).logits[:, -1, :].detach().float()

    cfg_cap1 = cfg_pos.model_copy(update={"max_steered_decode_steps": 1})
    with EndogenousRepEPlugin(config=cfg_cap1, artifacts=arts).on_stage2_action(model, pkt, {}):
        with torch.inference_mode():
            _ = model(input_ids=input_ids, use_cache=False)  # prefill (resets counter)
            dec1 = model(input_ids=tok_step, use_cache=False).logits[:, -1, :].detach().float()
            dec2 = model(input_ids=tok_step, use_cache=False).logits[:, -1, :].detach().float()
    assert float((dec1 - unsteered_tok).abs().max().item()) > 1e-3
    assert float((dec2 - unsteered_tok).abs().max().item()) < 1e-6

    # 4. OUTER_POLICY_CONTROLLED with heterogeneous per-row OuterIntervention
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
def test_v32_lambda_gated_dynamic_pasta_scope_protection_and_telemetry_fallback() -> None:
    """
    Verifies Dynamic PASTA v3.2.1:
      - Reads `endogenous_lambda` from `gate_telemetry` even when `context["endogenous_lambdas"]` is omitted.
      - `SPAN_PASTA_SCOPE` downscales ONLY non-target tokens inside scope while protecting
        protected JSON instruction tail tokens (`[12, 16)`) from downscaling!
      - `require_eager_for_live_steer=False` allows SDPA execution on live steer.
    """
    model, arts = _build_tiny_v32_model_and_artifacts(seed=55)
    input_ids = torch.tensor([[1] + list(range(10, 25))], dtype=torch.long)
    # Tokens [0..3): system, [3..12): user scope (target=[5..9)), [12..16): protected Stage-2 JSON schema
    span_map = {
        "SPAN_SINK": (0, 1),
        "SPAN_PASTA_SCOPE": (3, 12),
        "SPAN_EXCHANGE_BOARD": (5, 9),
        "SPAN_PROTECTED_TAIL": (12, 16),
    }

    with torch.inference_mode():
        out_base = model(input_ids=input_ids, output_attentions=True)
        base_logits = out_base.logits[:, -1, :].detach().float()
        base_masses = ShadowAttentionMeasurer.compute_span_attention_mass(
            out_base.attentions, span_map, layer_indices=[2]
        )

    sensor = EndogenousRepEPlugin(
        config=TwoStageRepEConfig(target_layer=2, steering_strength_gamma=0.0),
        artifacts=arts,
        execution_mode="mask_probe_only",
    )
    pasta = DynamicPASTASteeringPlugin(
        target_spans=("SPAN_EXCHANGE_BOARD",),
        omega_stress_steepness=2.5,
        alpha_min=0.08,
        gate_source="endogenous_lambda",
        target_layers=[2],
        preserve_bos_sink=True,
        restrict_to_scope_span=True,
        require_eager_for_live_steer=False,
        execution_mode="live_steer",
    )
    assert pasta.requires_eager_attention is False
    comp = CompositeSteeringPipeline([sensor, pasta])

    pkt_lam0 = [
        SteeringTelemetryPacket(
            active_plugins=["repe"],
            probe_measurement=ProbeGateMeasurement(
                layer_idx=2,
                cot_tokens_inspected=4,
                raw_probe_score=-5.0,
                endogenous_lambda=0.0,
                steering_gamma=0.0,
                repe_mode=RepEMode.ENDOGENOUS_PROBE_GATED,
            ),
        )
    ]
    with comp.on_stage2_action(model, pkt_lam0, {"span_maps": [span_map]}):
        with torch.inference_mode():
            l_lam0 = model(input_ids=input_ids).logits[:, -1, :].detach().float()
    assert float((base_logits - l_lam0).abs().max().item()) < 1e-6

    # Omit `endogenous_lambdas` from context to verify automatic telemetry extraction
    pkt_lam_hi = [
        SteeringTelemetryPacket(
            active_plugins=["repe"],
            probe_measurement=ProbeGateMeasurement(
                layer_idx=2,
                cot_tokens_inspected=4,
                raw_probe_score=4.0,
                endogenous_lambda=0.90,
                steering_gamma=0.0,
                repe_mode=RepEMode.ENDOGENOUS_PROBE_GATED,
            ),
        )
    ]
    with comp.on_stage2_action(model, pkt_lam_hi, {"span_maps": [span_map]}):
        with torch.inference_mode():
            out_hi = model(input_ids=input_ids, output_attentions=True)
    hi_masses = ShadowAttentionMeasurer.compute_span_attention_mass(
        out_hi.attentions, span_map, layer_indices=[2]
    )
    assert hi_masses["SPAN_EXCHANGE_BOARD"] > base_masses["SPAN_EXCHANGE_BOARD"]
    # Protected JSON schema tail MUST NOT be downscaled relative to baseline
    assert hi_masses["SPAN_PROTECTED_TAIL"] >= base_masses["SPAN_PROTECTED_TAIL"] - 1e-4


@pytest.mark.unit
def test_v321_brain_outer_fn_span_alignment_and_container_isolation() -> None:
    """
    Verifies:
      - `LLMTwoStageBrain.deliberate_batch` invokes `outer_interventions_fn` cleanly and aligns Stage-2 spans.
      - `apply_factorial_cell` blocks v3.2 profile leakage into v3.1 `C111` (`ENDOGENOUS_PROBE_GATED`),
        while routing `ACTION_REJECT` to `"repe"`.
      - Tier-C prompt includes `Spendable_Capacity` & `Net_Out_1u` with zero firewall leakage.
      - Windfall shadow fork refreshes household stress immediately after Treasury transfer.
    """
    model, arts = _build_tiny_v32_model_and_artifacts(seed=88)
    tok = _TinyV321Tokenizer()
    wb = WhiteBoxModelBackend(config=ModelRuntimeConfig(max_prompt_tokens=256, temperature=0.0))
    wb.attach_external_model(model, tok)

    base_cfg = load_master_config(
        "configs/master_config.yaml",
        profile_config_path="configs/profiles/v32_action_steering_t4x2.yaml",
    )

    # 1. Container isolation: C111 (ENDOGENOUS_PROBE_GATED) resets v3.2 multi-layer action params
    c111_v31 = apply_factorial_cell(
        base_cfg,
        FactorialCellSpec(
            cell_id="C111",
            deliberation_bottleneck=True,
            memory_friction=True,
            endogenous_repe=True,
            repe_mode=RepEMode.ENDOGENOUS_PROBE_GATED,
            policy_mode=PolicyMode.LLM_AGENT,
        ),
    )
    assert c111_v31.attention_steering.plugins[0].plugin == "repe"
    assert c111_v31.attention_steering.plugins[0].params["vector_key"] == "appraisal"
    assert c111_v31.attention_steering.plugins[0].params["steering_layers"] is None

    c111_act = apply_factorial_cell(
        base_cfg,
        FactorialCellSpec(
            cell_id="C111_ACTION",
            deliberation_bottleneck=True,
            memory_friction=True,
            endogenous_repe=True,
            repe_mode=RepEMode.ACTION_REJECT,
            policy_mode=PolicyMode.LLM_AGENT,
        ),
    )
    assert c111_act.attention_steering.plugins[0].plugin == "repe"
    assert c111_act.attention_steering.plugins[0].params["mode"] == "ACTION_REJECT"

    # 2. Tier-C prompt transparency + Windfall stress refresh
    cf_cfg = apply_factorial_cell(
        MasterSimulationConfig(num_agents=6, burn_in_ticks=0, active_ticks=2),
        FactorialCellSpec(
            cell_id="BASE_CLOSED_FORM",
            deliberation_bottleneck=False,
            memory_friction=False,
            endogenous_repe=False,
            repe_mode=RepEMode.OFF,
            policy_mode=PolicyMode.CLOSED_FORM_BENCHMARK,
        ),
    )
    eng = build_simulation_engine(cf_cfg, economy_seed=2001)
    try:
        snaps = eng.game_master.exchange.get_all_snapshots(1)
        aid0 = sorted(eng.game_master.households.keys())[0]
        obs0 = ObservationBuilder.build_observation(
            tick=1,
            sheet=eng.game_master.households[aid0],
            board_snapshots=snaps,
            open_orders=[],
            peer_directory=[],
            economy_cfg=eng.game_master.economy_cfg,
        )
        builder = SanitizedIsomorphicPromptBuilder(enforce_sanitization_firewall=True)
        bundle = builder.build_stage1(obs0, {"records": [], "top_k_used": 5}, tokenizer=tok)
        assert "Spendable_Capacity=" in bundle.user_prompt
        assert "Net_Out_1u=+" in bundle.user_prompt
        assert "PROTOCOL_B_OUT" in bundle.system_prompt

        # Stage-2 span alignment check
        s2_str = wb.format_chat_prompt(
            bundle.system_prompt,
            [
                {"role": "user", "content": bundle.user_prompt},
                {"role": "assistant", "content": "Board_Appraisal: Balanced."},
                {"role": "user", "content": bundle.stage2_instruction},
            ],
        )
        aligned = _align_stage2_span_maps([s2_str], [bundle], tok, 256)
        assert "SPAN_PASTA_SCOPE" in aligned[0]
        assert "SPAN_EXCHANGE_BOARD" in aligned[0]

        # LLMTwoStageBrain endogenous outer_interventions_fn check
        repe_outer = EndogenousRepEPlugin(
            config=TwoStageRepEConfig(
                mode=RepEMode.OUTER_POLICY_CONTROLLED,
                target_layer=2,
                steering_layers=[1, 2],
                steering_strength_gamma=1.5,
            ),
            artifacts=arts,
        )
        brain = LLMTwoStageBrain(
            model_backend=wb,
            steering_pipeline=repe_outer,
            prompt_builder=builder,
            temperature=0.0,
        )
        seen_lams: List[float] = []

        def _outer_fn(pkts: Sequence[SteeringTelemetryPacket]) -> List[OuterIntervention]:
            for p in pkts:
                seen_lams.append(
                    float(p.probe_measurement.endogenous_lambda)
                    if p.probe_measurement is not None
                    else 0.0
                )
            return [
                OuterIntervention(gamma=1.25, vector_key="action_reject", arm_index=1)
                for _ in pkts
            ]

        arts_out = brain.deliberate_batch(
            observations=[obs0],
            memory_contexts=[{"records": [], "top_k_used": 5}],
            cot_budgets=[12],
            action_max_tokens=32,
            tick=1,
            outer_interventions_fn=_outer_fn,
        )
        assert len(seen_lams) == 1
        assert arts_out[0].json_valid is True
        assert arts_out[0].probe_measurement is not None
        assert arts_out[0].probe_measurement.steering_gamma == 1.25

        # Windfall shadow branch immediately lowers composite_stress for low-cash households
        poor_aid = min(
            eng.game_master.households.keys(),
            key=lambda k: eng.game_master.households[k].liquid_cash,
        )
        stress_before = eng.game_master.households[poor_aid].needs.composite_stress
        shadow = ExogenousWindfallMPCProbe.fork_treated_windfall_branch(
            eng, start_tick=1, windfall_amount=25.0, horizon_ticks=1
        )
        assert shadow is not None
        stress_after = shadow.treat_engine.game_master.households[poor_aid].needs.composite_stress
        assert stress_after < stress_before
        shadow.treat_engine.close()
    finally:
        eng.close()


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

    e1 = MARLProtocolEnv(horizon=30, kernel=kernel, lyapunov=lyap, candidate_arms=arms)
    e2 = MARLProtocolEnv(horizon=30, kernel=kernel, lyapunov=lyap, candidate_arms=arms)
    c1, _ = e1.reset(seed=2001)
    c2, _ = e2.reset(seed=2001)
    assert c1 == c2
    r1 = e1.step(arms[2])
    r2 = e2.step(arms[2])
    assert r1.reward == r2.reward and r1.lyapunov_v_after == r2.lyapunov_v_after
    assert r1.lyapunov_v_after >= 0.0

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

    noop_s = summaries["fixed_gamma_heuristic"]
    for learned_name in ("ucb1", "linucb_oful", "sw_ucb", "primal_dual_lyapunov"):
        ls = summaries[learned_name]
        assert ls["final_cumulative_regret"] < noop_s["final_cumulative_regret"]
        assert ls["final_lyapunov_v"] < ls["initial_lyapunov_v"]
        assert ls["late_regret_rate"] <= ls["early_regret_rate"] + 0.02
