"""
Fast (<5s CPU) Single-Turn Counterfactual Sensitivity Probes (`P1` through `P5`)
running on a tiny 4-layer `Qwen2ForCausalLM` (`eager` attention).

Verifies:
  - P1: Non-vacuous `gamma=0` hook-attached bit-identity (`NEW-11`), monotonic KL
        dose-response (`Spearman >= 0.95`), relative norm cap, and `sign_flip` inversion.
  - P2: PASTA `mask_probe_only` bit-identity + counterfactual mass delta, PASTA
        `live_steer` exact parity (`< 1e-5`) with manual post-softmax renormalization,
        and `pasta_dynamic` calm bit-identity vs. high-stress attention shift.
  - P3: `additive_span` exact divergence between `prefill_only` and `prefill_and_decode`
        over multi-step KV-cache decode.
  - P4: `iti` head intervention bit-identity at `alpha=0`, exact opposite-sign shift for
        `+alpha` vs `-alpha` in linear regime, large-gain stability, and `requires_eager_attention is False`.
  - P5: Two-step orthonormal Gram-Schmidt orthogonality of `placebo` & `adjacent_concept`
        (`< 1e-5`), exact Sattolo within-tick derangement for `shuffled_lambda`,
        `CompositeSteeringPipeline` non-interference, and auto-discovery of all steering plugins.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from neuropolis.attention_steering.additive_span import AdditiveSpanBiasPlugin
from neuropolis.attention_steering.composite import CompositeSteeringPipeline
from neuropolis.attention_steering.controls import (
    AdjacentConceptControlPlugin,
    PlaceboOrthogonalControlPlugin,
    ShuffledLambdaControlPlugin,
    SignFlipControlPlugin,
)
from neuropolis.attention_steering.iti import ITISteeringPlugin
from neuropolis.attention_steering.noop import NoOpSteeringPlugin
from neuropolis.attention_steering.pasta import (
    PASTASteeringPlugin,
    compute_manual_pasta_renormalization,
)
from neuropolis.attention_steering.pasta_dynamic import DynamicPASTASteeringPlugin
from neuropolis.attention_steering.repe import (
    DisjointRepEArtifacts,
    EndogenousRepEPlugin,
    orthogonalize_against_basis,
)
from neuropolis.attention_steering.shadow_measure import ShadowAttentionMeasurer
from neuropolis.core.contracts import (
    ProbeGateMeasurement,
    RepEMode,
    SteeringTelemetryPacket,
    TwoStageRepEConfig,
)
from neuropolis.core.protocols import ISteeringPlugin
from neuropolis.core.registry import PLUGIN_REGISTRY, PluginNamespace


def _build_tiny_qwen2_and_artifacts(
    seed: int = 42,
) -> Tuple[Qwen2ForCausalLM, DisjointRepEArtifacts]:
    torch.manual_seed(seed)
    q_cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        _attn_implementation="eager",
    )
    model = Qwen2ForCausalLM(q_cfg).eval()
    for param in model.parameters():
        param.requires_grad = False

    gen = torch.Generator(device="cpu").manual_seed(seed + 100)
    w = F.normalize(torch.randn((64,), generator=gen), p=2, dim=0)
    v = F.normalize(torch.randn((64,), generator=gen), p=2, dim=0)
    vp = orthogonalize_against_basis(torch.randn((64,), generator=gen), [v, w])
    va = orthogonalize_against_basis(torch.randn((64,), generator=gen), [v])

    artifacts = DisjointRepEArtifacts(
        model_id="tiny-qwen2-ci",
        concept_name="perceived_inequity",
        target_layer=2,
        hidden_size=64,
        probe_weights=w,
        probe_bias=0.0,
        steering_vector=v,
        placebo_vector=vp,
        adjacent_concept_vector=va,
        probe_test_auroc=0.96,
        probe_permutation_p=0.005,
        probe_steering_cosine=float(torch.dot(w, v).item()),
        placebo_orthogonality_cosine=float(torch.dot(vp, v).item()),
        adjacent_orthogonality_cosine=float(torch.dot(va, v).item()),
        extracted_from_model=False,
    )
    return (model, artifacts)


def _fixed_packet(lam: float, gamma: float, mode: RepEMode) -> SteeringTelemetryPacket:
    return SteeringTelemetryPacket(
        active_plugins=["repe"],
        probe_measurement=ProbeGateMeasurement(
            layer_idx=2,
            cot_tokens_inspected=4,
            raw_probe_score=1.5,
            endogenous_lambda=lam,
            steering_gamma=gamma,
            repe_mode=mode,
        ),
    )


@pytest.mark.sensitivity
def test_p1_repe_gamma_zero_hook_attached_and_monotone_dose_response() -> None:
    """
    P1: Non-vacuous `gamma=0` hook-attached bit-identity (`NEW-11`), monotonic KL
    dose-response across `gamma in {0, 2, 4, 6, 8}`, norm cap, and `sign_flip` inversion.
    """
    model, artifacts = _build_tiny_qwen2_and_artifacts(seed=42)
    input_ids = torch.tensor([[1, 12, 24, 36, 48, 60, 72, 84, 96, 108]], dtype=torch.long)

    with torch.inference_mode():
        base_logits = model(input_ids=input_ids).logits[:, -1, :].detach().float()

    cfg_g0 = TwoStageRepEConfig(
        target_layer=2,
        steering_strength_gamma=0.0,
        force_attach_zero_gamma=True,
    )
    repe_g0 = EndogenousRepEPlugin(config=cfg_g0, artifacts=artifacts)
    pkt_g0 = [_fixed_packet(0.85, 0.0, RepEMode.ENDOGENOUS_PROBE_GATED)]
    with repe_g0.on_stage2_action(model, pkt_g0, {}):
        with torch.inference_mode():
            g0_logits = model(input_ids=input_ids).logits[:, -1, :].detach().float()

    assert float((base_logits - g0_logits).abs().max().item()) < 1e-6
    assert pkt_g0[0].probe_measurement is not None
    assert pkt_g0[0].probe_measurement.relative_residual_norm_ratio == 0.0

    gammas = [0.0, 2.0, 4.0, 6.0, 8.0]
    kls: List[float] = []
    logits_pos4: torch.Tensor = base_logits

    for g_val in gammas:
        cfg_g = TwoStageRepEConfig(
            target_layer=2,
            steering_strength_gamma=g_val,
            max_relative_norm_ratio=0.25,
            force_attach_zero_gamma=True,
        )
        plugin = EndogenousRepEPlugin(config=cfg_g, artifacts=artifacts)
        pkts = [_fixed_packet(0.85, g_val, RepEMode.ENDOGENOUS_PROBE_GATED)]
        with plugin.on_stage2_action(model, pkts, {}):
            with torch.inference_mode():
                l_g = model(input_ids=input_ids).logits[:, -1, :].detach().float()
        kl_val = ShadowAttentionMeasurer.compute_first_token_kl(base_logits, l_g)[0]
        kls.append(kl_val)
        assert pkts[0].probe_measurement is not None
        assert pkts[0].probe_measurement.max_relative_residual_norm_ratio <= 0.25 + 1e-5
        if g_val == 4.0:
            logits_pos4 = l_g

    r_g = np.argsort(np.argsort(gammas)).astype(np.float64)
    r_k = np.argsort(np.argsort(kls)).astype(np.float64)
    spearman = float(np.corrcoef(r_g, r_k)[0, 1])
    assert spearman >= 0.95
    assert kls[-1] > kls[0]

    sign_flip = SignFlipControlPlugin(
        target_layer=2, steering_strength_gamma=4.0, artifacts=artifacts
    )
    pkts_neg = [_fixed_packet(0.85, -4.0, RepEMode.SIGN_FLIP)]
    with sign_flip.on_stage2_action(model, pkts_neg, {}):
        with torch.inference_mode():
            logits_neg4 = model(input_ids=input_ids).logits[:, -1, :].detach().float()

    delta_pos = (logits_pos4 - base_logits).squeeze(0)
    delta_neg = (logits_neg4 - base_logits).squeeze(0)
    cos_dir = float(F.cosine_similarity(delta_pos, delta_neg, dim=0).item())
    assert cos_dir < -0.50


@pytest.mark.sensitivity
def test_p2_pasta_mask_probe_only_live_steer_and_dynamic() -> None:
    """
    P2: PASTA `mask_probe_only` leaves logits bit-identical while reporting positive
    counterfactual delta; `live_steer` matches manual post-softmax PASTA to `< 1e-5`
    and boosts target-span attention mass `>= +0.18`; `pasta_dynamic` scales with stress.
    """
    model, _ = _build_tiny_qwen2_and_artifacts(seed=7)
    input_ids = torch.tensor([[1] + list(range(10, 25))], dtype=torch.long)
    span_map = {"SPAN_DRIVES_AND_FINANCE": (6, 12)}
    ctx: Dict[str, object] = {"span_maps": [span_map]}

    with torch.inference_mode():
        out_base = model(input_ids=input_ids, output_attentions=True)
        base_logits = out_base.logits[:, -1, :].detach().float()
        base_attns = tuple(a.detach().float() for a in out_base.attentions)

    base_mass = ShadowAttentionMeasurer.compute_span_attention_mass(
        base_attns, span_map, layer_indices=[2]
    )["SPAN_DRIVES_AND_FINANCE"]

    pasta_probe = PASTASteeringPlugin(
        target_spans=("SPAN_DRIVES_AND_FINANCE",),
        alpha_downscale=0.10,
        target_layers=[2],
        execution_mode="mask_probe_only",
    )
    with pasta_probe.on_stage2_action(model, [], ctx):
        with torch.inference_mode():
            out_probe = model(input_ids=input_ids, output_attentions=True)
            probe_logits = out_probe.logits[:, -1, :].detach().float()
    assert float((base_logits - probe_logits).abs().max().item()) < 1e-6
    diag = pasta_probe.compute_gate_telemetry(1, ctx)[0].plugin_diagnostics["pasta"]
    assert diag["probe_counterfactual_delta_mass"] > 0.15

    pasta_live = PASTASteeringPlugin(
        target_spans=("SPAN_DRIVES_AND_FINANCE",),
        alpha_downscale=0.10,
        target_layers=[2],
        target_heads=[0, 2],
        execution_mode="live_steer",
    )
    with pasta_live.on_stage2_action(model, [], ctx):
        with torch.inference_mode():
            out_live = model(input_ids=input_ids, output_attentions=True)
            live_attns = tuple(a.detach().float() for a in out_live.attentions)

    focus_mask = torch.zeros((1, 16), dtype=torch.bool)
    focus_mask[0, 6:12] = True
    manual_l2 = compute_manual_pasta_renormalization(
        base_attns[2], focus_mask, alpha_downscale=0.10, head_indices=[0, 2]
    )
    assert float((live_attns[2] - manual_l2).abs().max().item()) < 1e-5

    pasta_all_heads = PASTASteeringPlugin(
        target_spans=("SPAN_DRIVES_AND_FINANCE",),
        alpha_downscale=0.10,
        target_layers=[2],
        execution_mode="live_steer",
    )
    with pasta_all_heads.on_stage2_action(model, [], ctx):
        with torch.inference_mode():
            out_all = model(input_ids=input_ids, output_attentions=True)
            all_attns = tuple(a.detach().float() for a in out_all.attentions)
    live_mass = ShadowAttentionMeasurer.compute_span_attention_mass(
        all_attns, span_map, layer_indices=[2]
    )["SPAN_DRIVES_AND_FINANCE"]
    assert (live_mass - base_mass) >= 0.18

    dyn_pasta = DynamicPASTASteeringPlugin(
        target_spans=("SPAN_DRIVES_AND_FINANCE",),
        omega_stress_steepness=2.5,
        target_layers=[2],
        execution_mode="live_steer",
    )
    with dyn_pasta.on_stage2_action(
        model, [], {"span_maps": [span_map], "agent_stress_list": [0.0]}
    ):
        with torch.inference_mode():
            calm_logits = model(input_ids=input_ids).logits[:, -1, :].detach().float()
    assert float((base_logits - calm_logits).abs().max().item()) < 1e-6

    with dyn_pasta.on_stage2_action(
        model, [], {"span_maps": [span_map], "agent_stress_list": [0.95]}
    ):
        with torch.inference_mode():
            out_str = model(input_ids=input_ids, output_attentions=True)
            str_attns = tuple(a.detach().float() for a in out_str.attentions)
    str_mass = ShadowAttentionMeasurer.compute_span_attention_mass(
        str_attns, span_map, layer_indices=[2]
    )["SPAN_DRIVES_AND_FINANCE"]
    assert (str_mass - base_mass) >= 0.18


@pytest.mark.sensitivity
def test_p3_additive_span_prefill_only_vs_prefill_and_decode() -> None:
    """
    P3: Confirms `prefill_and_decode` biases BOTH prompt prefill AND KV-cached decode
    steps, diverging strictly from `prefill_only` on autoregressive decode step `k=2`.
    """
    model, _ = _build_tiny_qwen2_and_artifacts(seed=13)
    prompt_ids = torch.tensor(
        [[1, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]], dtype=torch.long
    )
    next_tok_1 = torch.tensor([[40]], dtype=torch.long)
    next_tok_2 = torch.tensor([[44]], dtype=torch.long)
    span_map = {"SPAN_TARGET": (4, 9)}
    ctx: Dict[str, object] = {"span_maps": [span_map]}

    def _run_cached_rollout(scope: str) -> Tuple[torch.Tensor, float]:
        plugin = AdditiveSpanBiasPlugin(
            target_spans=("SPAN_TARGET",),
            alpha_bias=4.0,
            target_layers=[2],
            apply_scope=scope,  # type: ignore[arg-type]
        )
        with plugin.on_stage2_action(model, [], ctx):
            with torch.inference_mode():
                o0 = model(input_ids=prompt_ids, use_cache=True)
                o1 = model(
                    input_ids=next_tok_1,
                    past_key_values=o0.past_key_values,
                    use_cache=True,
                )
                o2 = model(
                    input_ids=next_tok_2,
                    past_key_values=o1.past_key_values,
                    use_cache=True,
                    output_attentions=True,
                )
                dec_mass = ShadowAttentionMeasurer.compute_span_attention_mass(
                    o2.attentions, span_map, layer_indices=[2]
                )["SPAN_TARGET"]
                return (o2.logits[:, -1, :].detach().float(), dec_mass)

    logits_po, mass_po = _run_cached_rollout("prefill_only")
    logits_pd, mass_pd = _run_cached_rollout("prefill_and_decode")

    assert (mass_pd - mass_po) > 0.10
    assert float((logits_pd - logits_po).abs().max().item()) > 1e-3


@pytest.mark.sensitivity
def test_p4_iti_head_intervention_direction_and_stability() -> None:
    """
    P4: ITI shifts calibrated attention heads cleanly with `requires_eager_attention=False`,
    bit-identity at `alpha=0`, exact `-1.0` opposition at `o_proj` output, strong negative
    final-logit shift at linear scale (`alpha=0.35`), and finite stability at `alpha=2.5`.
    """
    model, _ = _build_tiny_qwen2_and_artifacts(seed=21)
    input_ids = torch.tensor([[1, 7, 14, 21, 28, 35, 42, 49]], dtype=torch.long)

    gen = torch.Generator(device="cpu").manual_seed(99)
    head_dirs = {
        (2, 0): (F.normalize(torch.randn((16,), generator=gen), p=2, dim=0), 1.0),
        (2, 2): (F.normalize(torch.randn((16,), generator=gen), p=2, dim=0), 1.0),
    }

    captured_oproj: List[torch.Tensor] = []

    def _cap_oproj(mod: object, inp: object, out: torch.Tensor) -> None:
        captured_oproj.append(out[:, -1, :].detach().float().clone())

    h_cap = model.model.layers[2].self_attn.o_proj.register_forward_hook(_cap_oproj)
    try:
        with torch.inference_mode():
            base_logits = model(input_ids=input_ids).logits[:, -1, :].detach().float()
        base_oproj = captured_oproj[-1]

        iti_zero = ITISteeringPlugin(alpha_iti=0.0, head_directions=head_dirs)
        assert iti_zero.requires_eager_attention is False
        with iti_zero.on_stage2_action(model, [], {}):
            with torch.inference_mode():
                l_zero = model(input_ids=input_ids).logits[:, -1, :].detach().float()
        assert float((base_logits - l_zero).abs().max().item()) < 1e-6

        iti_pos = ITISteeringPlugin(alpha_iti=0.35, head_directions=head_dirs)
        iti_neg = ITISteeringPlugin(alpha_iti=-0.35, head_directions=head_dirs)
        with iti_pos.on_stage2_action(model, [], {}):
            with torch.inference_mode():
                l_pos = model(input_ids=input_ids).logits[:, -1, :].detach().float()
        oproj_pos = captured_oproj[-1]

        with iti_neg.on_stage2_action(model, [], {}):
            with torch.inference_mode():
                l_neg = model(input_ids=input_ids).logits[:, -1, :].detach().float()
        oproj_neg = captured_oproj[-1]

        # Exact linearity at layer 2 o_proj output: cos == -1.0
        cos_oproj = float(
            F.cosine_similarity(
                (oproj_pos - base_oproj).squeeze(0),
                (oproj_neg - base_oproj).squeeze(0),
                dim=0,
            ).item()
        )
        assert cos_oproj < -0.999

        # Strong opposite shift on final model logits
        d_pos = (l_pos - base_logits).squeeze(0)
        d_neg = (l_neg - base_logits).squeeze(0)
        assert float(d_pos.norm().item()) > 1e-3
        assert float(F.cosine_similarity(d_pos, d_neg, dim=0).item()) < -0.70

        # High-gain finite stability check (alpha=2.5)
        iti_hi = ITISteeringPlugin(alpha_iti=2.5, head_directions=head_dirs)
        with iti_hi.on_stage2_action(model, [], {}):
            with torch.inference_mode():
                l_hi = model(input_ids=input_ids).logits[:, -1, :].detach().float()
        assert torch.isfinite(l_hi).all()
    finally:
        h_cap.remove()


@pytest.mark.sensitivity
def test_p5_controls_orthogonality_derangement_composite_and_discovery() -> None:
    """
    P5: Verifies exact two-step Gram-Schmidt orthogonality of `placebo` & `adjacent_concept`
    (`< 1e-5`), exact fixed-point-free derangement in `shuffled_lambda`, non-interference in
    `CompositeSteeringPipeline`, and auto-discovery of all Sprint 2 steering plugins.
    """
    model, artifacts = _build_tiny_qwen2_and_artifacts(seed=31)

    assert abs(float(torch.dot(artifacts.placebo_vector, artifacts.steering_vector).item())) < 1e-5
    assert abs(float(torch.dot(artifacts.placebo_vector, artifacts.probe_weights).item())) < 1e-5
    assert abs(float(torch.dot(artifacts.adjacent_concept_vector, artifacts.steering_vector).item())) < 1e-5

    shuf = ShuffledLambdaControlPlugin(target_layer=2, artifacts=artifacts, seed=77)
    w_unit = F.normalize(artifacts.probe_weights, p=2, dim=0)
    scales = torch.tensor([-3.0, -1.5, -0.3, 0.4, 1.8, 3.2], dtype=torch.float32).unsqueeze(1)
    shuf._last_pooled_cpu = scales * w_unit.unsqueeze(0)
    shuf._last_tokens_inspected = 10

    raw_repe = EndogenousRepEPlugin(target_layer=2, artifacts=artifacts)
    raw_repe._last_pooled_cpu = shuf._last_pooled_cpu.clone()
    raw_repe._last_tokens_inspected = 10

    true_lams = [
        p.probe_measurement.endogenous_lambda
        for p in raw_repe.compute_gate_telemetry(6, {})
        if p.probe_measurement is not None
    ]
    shuf_lams = [
        p.probe_measurement.endogenous_lambda
        for p in shuf.compute_gate_telemetry(6, {})
        if p.probe_measurement is not None
    ]
    assert sorted(true_lams) == sorted(shuf_lams)
    for i in range(6):
        assert shuf_lams[i] != true_lams[i]

    input_ids = torch.tensor([[1, 4, 8, 12, 16, 20, 24, 28, 32, 36]], dtype=torch.long)
    span_map = {"SPAN_DRIVES_AND_FINANCE": (3, 7)}
    ctx: Dict[str, object] = {"span_maps": [span_map]}

    repe_only = EndogenousRepEPlugin(
        target_layer=2, steering_strength_gamma=3.0, artifacts=artifacts
    )
    pasta_ro = PASTASteeringPlugin(
        target_spans=("SPAN_DRIVES_AND_FINANCE",),
        alpha_downscale=0.15,
        target_layers=[2],
        execution_mode="mask_probe_only",
    )
    comp = CompositeSteeringPipeline([repe_only, pasta_ro])
    assert comp.requires_whitebox is True
    assert comp.requires_eager_attention is True

    pkts = [_fixed_packet(0.80, 3.0, RepEMode.ENDOGENOUS_PROBE_GATED)]
    with repe_only.on_stage2_action(model, pkts, ctx):
        with torch.inference_mode():
            l_repe = model(input_ids=input_ids, output_attentions=True).logits[:, -1, :].float()
    with comp.on_stage2_action(model, pkts, ctx):
        with torch.inference_mode():
            l_comp = model(input_ids=input_ids, output_attentions=True).logits[:, -1, :].float()
    assert float((l_repe - l_comp).abs().max().item()) < 1e-6

    PLUGIN_REGISTRY.discover("neuropolis", force_rescan=True)
    expected = (
        "noop",
        "repe",
        "controls",
        "placebo_orthogonal",
        "adjacent_concept",
        "sign_flip",
        "shuffled_lambda",
        "pasta",
        "pasta_dynamic",
        "iti",
        "additive_span",
    )
    for name in expected:
        assert PLUGIN_REGISTRY.has(PluginNamespace.ATTENTION_STEERING, name)
        inst = PLUGIN_REGISTRY.create(PluginNamespace.ATTENTION_STEERING, name)
        assert isinstance(inst, ISteeringPlugin)
    assert isinstance(NoOpSteeringPlugin(), ISteeringPlugin)
    assert isinstance(PlaceboOrthogonalControlPlugin(artifacts=artifacts), ISteeringPlugin)
    assert isinstance(AdjacentConceptControlPlugin(artifacts=artifacts), ISteeringPlugin)
