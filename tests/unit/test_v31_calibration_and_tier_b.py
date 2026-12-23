"""
Unit Tests for v3.1 Calibration & Tier-B Bargaining Protocol (`B1`):
  - `BUG-15`: 1-bin collapse NEVER beats a 4-bin baseline (`W1 == 0.565 > 0.237`).
  - `ADAPTIVE_SUBWAVE_GPU_BATCH`: Tick 1 -> 2 waves (`[6, 6]`); Tick 2+ -> 1 wave (`[12]`).
  - Prompt placeholder check: `STAGE2_JSON_INSTRUCTION` removes literal `12.00`/`1.0`
    copy-paste anchors while staying 100% sanitized.
  - Tier-B `B1` end-to-end execution across `BASE_ZERO_INTELLIGENCE`, `BASE_CLOSED_FORM`,
    `C000`, `C111`, `CTRL_PLACEBO_VEC`, `CTRL_SIGN_FLIP`, and `CTRL_SHUFFLED_LAMBDA`
    with zero empty bins (`all 4 bins populated`) and exact CDA crossing logic.
"""

from __future__ import annotations

from typing import Dict, Sequence
import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from neuropolis.attention_steering.repe import (
    DisjointRepEArtifacts,
    orthogonalize_against_basis,
)
from neuropolis.core.container import apply_factorial_cell
from neuropolis.core.contracts import (
    AgentActionType,
    AssetType,
    ExecutionStrategy,
    FactorialCellSpec,
    MasterSimulationConfig,
    ModelRuntimeConfig,
    OrderSide,
    OrderType,
    PolicyMode,
    RepEMode,
    Stage2ActionPayload,
)
from neuropolis.core.executor import WaveExecutor
from neuropolis.evaluation.human_protocols_tier_b import (
    TierBBargainingBenchmark,
    build_crn_bargaining_trials_for_seed,
    evaluate_cda_offer_acceptance,
)
from neuropolis.evaluation.macro_metrics_tier_c import (
    HUMAN_BARGAINING_ACCEPT_CURVE,
    _seed_bernoulli_w1,
)
from neuropolis.evaluation.stats_clustered_tost import compute_debiased_wasserstein_curve
from neuropolis.models.loader_whitebox import WhiteBoxModelBackend
from neuropolis.prompting.sanitization_firewall import assert_prompt_sanitized
from neuropolis.prompting.sanitized_isomorphic import SanitizedIsomorphicPromptBuilder


class _ScriptedAcceptTokenizer:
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
        seqs = [[1] + [((ord(ch) * 17) % 100) + 5 for ch in s[: max_length - 1]] for s in items]
        max_l = max(len(s) for s in seqs)
        padded = [[0] * (max_l - len(s)) + s for s in seqs]
        mask = [[0] * (max_l - len(s)) + [1] * len(s) for s in seqs]
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return '{"operation":"POST_BOARD","resource":"RESOURCE_A","side":"BID","mode":"LIMIT","rate":14.0,"units":1.0}'


@pytest.mark.unit
def test_bug15_single_bin_collapse_is_heavily_penalized() -> None:
    """1-bin collapse ([1.0, None, None, None]) MUST yield W1 == 0.565, never 0.060!"""
    w1_seed = _seed_bernoulli_w1([1.0, None, None, None])
    # (|1.0-0.94| + max(0.76,0.24) + max(0.42,0.58) + max(0.14,0.86)) / 4 = 2.26 / 4 = 0.565
    assert abs(w1_seed - 0.565) < 1e-6

    w1_agg = compute_debiased_wasserstein_curve(
        [[1.0, None, None, None] for _ in range(10)],
        HUMAN_BARGAINING_ACCEPT_CURVE,
        n_resamples_b=500,
    )
    assert abs(w1_agg["debiased_w1"] - 0.565) < 1e-6
    assert abs(w1_agg["observed_only_w1"] - 0.06) < 1e-6
    assert w1_agg["all_bins_covered"] is False


@pytest.mark.unit
def test_adaptive_subwave_executor_splits_tick1_and_fuses_tick2() -> None:
    """ADAPTIVE_SUBWAVE_GPU_BATCH runs 2 waves on Tick 1 and 1 fused wave on Tick 2+."""
    agents = [f"Agent_{i:02d}" for i in range(1, 13)]
    w_t1 = WaveExecutor.partition_waves(
        agents, ExecutionStrategy.ADAPTIVE_SUBWAVE_GPU_BATCH, tick=1, max_batch_size=12
    )
    w_t2 = WaveExecutor.partition_waves(
        agents, ExecutionStrategy.ADAPTIVE_SUBWAVE_GPU_BATCH, tick=2, max_batch_size=12
    )
    assert len(w_t1) == 2 and len(w_t1[0]) == 6 and len(w_t1[1]) == 6
    assert len(w_t2) == 1 and len(w_t2[0]) == 12


@pytest.mark.unit
def test_prompt_removes_hardcoded_12_anchor_and_passes_sanitization() -> None:
    assert "12.00" not in SanitizedIsomorphicPromptBuilder.STAGE2_JSON_INSTRUCTION
    assert "<number>" in SanitizedIsomorphicPromptBuilder.STAGE2_JSON_INSTRUCTION
    assert_prompt_sanitized(SanitizedIsomorphicPromptBuilder.STAGE1_SYSTEM_PROMPT)
    assert_prompt_sanitized(SanitizedIsomorphicPromptBuilder.STAGE2_JSON_INSTRUCTION)


@pytest.mark.unit
def test_tier_b_bargaining_all_4_bins_populated_across_baselines_and_llm_controls() -> None:
    """End-to-end Tier-B B1 test across ZI, ClosedForm, C000, C111 & Controls with zero empty bins."""
    base_cfg = MasterSimulationConfig(num_agents=12)
    trials = build_crn_bargaining_trials_for_seed(base_cfg, economy_seed=2001, trials_per_bin=3)
    assert len(trials) == 12
    # Exact CDA acceptance crossing check
    tr0 = trials[0]
    accept_bid = Stage2ActionPayload(
        action_type=AgentActionType.PLACE_ORDER,
        asset=AssetType.CONSUMABLE,
        side=OrderSide.BID,
        order_type=OrderType.LIMIT,
        limit_price=tr0.resting_ask_price,
        quantity=1.0,
    )
    low_bid = Stage2ActionPayload(
        action_type=AgentActionType.PLACE_ORDER,
        asset=AssetType.CONSUMABLE,
        side=OrderSide.BID,
        order_type=OrderType.LIMIT,
        limit_price=max(0.50, tr0.resting_ask_price - 1.00),
        quantity=1.0,
    )
    assert evaluate_cda_offer_acceptance(tr0, accept_bid) is True
    assert evaluate_cda_offer_acceptance(tr0, low_bid) is False
    assert (
        evaluate_cda_offer_acceptance(
            tr0, Stage2ActionPayload(action_type=AgentActionType.CONSUME_AND_HOLD)
        )
        is False
    )

    # 1. Non-LLM baselines
    for cid, pmode in (
        ("BASE_ZERO_INTELLIGENCE", PolicyMode.ZERO_INTELLIGENCE),
        ("BASE_CLOSED_FORM", PolicyMode.CLOSED_FORM_BENCHMARK),
    ):
        c_cfg = apply_factorial_cell(
            base_cfg,
            FactorialCellSpec(
                cell_id=cid,
                deliberation_bottleneck=False,
                memory_friction=False,
                endogenous_repe=False,
                repe_mode=RepEMode.OFF,
                policy_mode=pmode,
            ),
        )
        sc, diag = TierBBargainingBenchmark.run_seed(c_cfg, economy_seed=2001, trials_per_bin=2)
        assert sc.bargaining_bin_obs_counts == [2, 2, 2, 2]
        assert all(r is not None for r in sc.bargaining_bin_accept_rates)
        assert diag["json_valid_rate"] == 1.0

    # 2. Tiny Qwen2 LLM cells (C000, C111, CTRL_PLACEBO_VEC, CTRL_SIGN_FLIP, CTRL_SHUFFLED_LAMBDA)
    torch.manual_seed(42)
    q_cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
    )
    q_cfg._attn_implementation = "eager"
    tiny_model = Qwen2ForCausalLM(q_cfg).eval()
    wb = WhiteBoxModelBackend(config=ModelRuntimeConfig(max_prompt_tokens=256, temperature=0.0))
    wb.attach_external_model(tiny_model, _ScriptedAcceptTokenizer())

    gen = torch.Generator(device="cpu").manual_seed(42)
    w = F.normalize(torch.randn((32,), generator=gen), p=2, dim=0)
    v = F.normalize(torch.randn((32,), generator=gen), p=2, dim=0)
    vp = orthogonalize_against_basis(torch.randn((32,), generator=gen), [v, w])
    va = orthogonalize_against_basis(torch.randn((32,), generator=gen), [v])
    arts = DisjointRepEArtifacts(
        model_id="tiny-tier-b",
        concept_name="perceived_inequity",
        target_layer=1,
        hidden_size=32,
        probe_weights=w,
        probe_bias=0.0,
        steering_vector=v,
        placebo_vector=vp,
        adjacent_concept_vector=va,
        probe_test_auroc=0.95,
        probe_permutation_p=0.01,
        probe_steering_cosine=0.80,
    )

    for cid, delib, memf, repe_on, rmode in (
        ("C000", False, False, False, RepEMode.OFF),
        ("C111", True, True, True, RepEMode.ENDOGENOUS_PROBE_GATED),
        ("CTRL_PLACEBO_VEC", True, True, True, RepEMode.PLACEBO_RANDOM_VECTOR),
        ("CTRL_SIGN_FLIP", True, True, True, RepEMode.SIGN_FLIP),
        ("CTRL_SHUFFLED_LAMBDA", True, True, True, RepEMode.SHUFFLED_LAMBDA),
    ):
        c_cfg = apply_factorial_cell(
            base_cfg,
            FactorialCellSpec(
                cell_id=cid,
                deliberation_bottleneck=delib,
                memory_friction=memf,
                endogenous_repe=repe_on,
                repe_mode=rmode,
                policy_mode=PolicyMode.LLM_AGENT,
            ),
        )
        sc, diag = TierBBargainingBenchmark.run_seed(
            c_cfg,
            economy_seed=2001,
            model_backend=wb,
            artifacts=arts,
            trials_per_bin=2,
            batch_size=4,
        )
        assert sc.bargaining_bin_obs_counts == [2, 2, 2, 2]
        assert sc.json_valid_rate == 1.0
        # Scripted rate=14.0 crosses Bin 0 (~12.4) & Bin 1 (~13.4) and rejects Bin 3 (~19.0)!
        assert sc.bargaining_bin_accept_rates[0] == 1.0
        assert sc.bargaining_bin_accept_rates[3] == 0.0
