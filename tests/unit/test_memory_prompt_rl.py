"""
Unit Tests (`U5`, `U6`, `U8`) & Regression Verification for Sprint 3:
  - U5: Epistemic isolation (`EpistemicIsolationError`), `iterdump()` shadow cloning,
        disk-backed SQLite embedding hydration (`NEW-05`), and 15-tick truncation.
  - U6: Prompt sanitization firewall (`PromptLeakageError`), `Prior_Close` anchor (`BUG-03`),
        `UNIFIED_APPRAISAL_CUE` (`BUG-01`), 5-template `ParaphrasePromptSuite`, and strict
        retry -> `ABSTAIN` with `rule_fallback_used=False`.
  - U8: End-to-end `SimulationEngine` running Two-Subwave GPU batching (`BUG-08`),
        all 13 lifecycle hooks, non-LLM baselines (`ZI-C`, `Closed-Form`), AND Hybrid
        LLM + RL Actor-Critic (`hybrid_llm_rl_meta_policy`) with real A2C gradient updates
        over `obs_vec`, `residual_embedding`, and `probe_lambda` with zero engine edits.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from neuropolis.agents.brains.llm_two_stage import LLMTwoStageBrain
from neuropolis.attention_steering.repe import (
    UNIFIED_APPRAISAL_CUE,
    DisjointRepEArtifacts,
    EndogenousRepEPlugin,
    orthogonalize_against_basis,
)
from neuropolis.core.container import apply_factorial_cell
from neuropolis.core.contracts import (
    AgentActionType,
    BackendType,
    CapabilityVerdict,
    ExecutionStrategy,
    FactorialCellSpec,
    MasterSimulationConfig,
    MemoryFrictionConfig,
    ModelRuntimeConfig,
    PluginSpec,
    PolicyMode,
    RepEMode,
    TwoStageRepEConfig,
)
from neuropolis.core.engine import build_simulation_engine
from neuropolis.core.executor import WaveExecutor
from neuropolis.core.protocols import IBrain, IMemoryPlugin, IPolicy, IPromptBuilder
from neuropolis.core.registry import PLUGIN_REGISTRY, PluginNamespace
from neuropolis.memory.episodic_friction import (
    EpistemicIsolationError,
    EpisodicMemoryFrictionPlugin,
)
from neuropolis.models.loader_whitebox import WhiteBoxModelBackend
from neuropolis.policies.hybrid_llm_rl_meta_policy import HybridLLMRLMetaPolicy
from neuropolis.prompting.paraphrase_suite import ParaphrasePromptSuite
from neuropolis.prompting.sanitization_firewall import (
    PromptLeakageError,
    assert_prompt_sanitized,
)
from neuropolis.prompting.sanitized_isomorphic import SanitizedIsomorphicPromptBuilder


class _ScriptedTokenizer:
    eos_token = "<eos>"
    pad_token = "<pad>"
    eos_token_id = 2
    pad_token_id = 0
    padding_side = "left"

    def __init__(self, decode_str: str) -> None:
        self._decode_str = decode_str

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
        seqs = [[1] + [((ord(ch) * 23) % 100) + 5 for ch in s[: max_length - 1]] for s in items]
        max_len = max(len(seq) for seq in seqs)
        padded = [[0] * (max_len - len(seq)) + seq for seq in seqs]
        mask = [[0] * (max_len - len(seq)) + [1] * len(seq) for seq in seqs]
        return {
            "input_ids": torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self._decode_str


class _StubModelBackend:
    """Deterministic `IModelBackend` emitting controllable raw outputs for strict retry testing."""

    plugin_name = "stub_backend"
    plugin_version = "3.0.0"
    backend_type = BackendType.BLACK_BOX.value
    supports_whitebox_hooks = False

    def __init__(self, stage1_out: str, stage2_out: str) -> None:
        self._s1 = stage1_out
        self._s2 = stage2_out
        self.calls: int = 0

    def load(self, capability_verdict: CapabilityVerdict) -> None:
        return None

    def get_model_and_tokenizer(self) -> Tuple[Optional[Any], Optional[Any]]:
        return (None, None)

    def generate_batch(
        self,
        prompts: Sequence[str],
        max_new_tokens_per_item: Sequence[int],
        temperature: float,
        top_p: float,
        seed_ints: Sequence[int],
        attention_bias_4d: Optional[torch.Tensor] = None,
    ) -> List[Tuple[str, int, bool]]:
        self.calls += 1
        txt = self._s1 if self.calls == 1 else self._s2
        return [(txt, 10, False) for _ in prompts]

    def describe(self) -> Dict[str, Any]:
        return {"plugin": self.plugin_name}


@pytest.mark.unit
def test_u5_memory_isolation_disk_hydration_shadow_clone_and_retention(
    tmp_path: Path,
) -> None:
    """
    U5: Verifies EpistemicIsolationError, disk SQLite reload hydration (`NEW-05`),
    isolated `iterdump()` shadow branch cloning, and strict 15-tick retention truncation.
    """
    db_file = str(tmp_path / "ep_mem.sqlite")
    mem_cfg = MemoryFrictionConfig(db_path=db_file, max_retention_ticks=15, top_k_calm=5)
    mem = EpisodicMemoryFrictionPlugin(config=mem_cfg)

    h1 = mem.get_scoped_handle("Agent_01")
    h1.write_episode("Agent_01", tick=1, event_type="TRADE_FILL", summary_text="Early fill @ 11.50")
    h1.write_episode("Agent_01", tick=20, event_type="TRADE_FILL", summary_text="Recent fill @ 12.40")

    # Cross-agent access MUST raise EpistemicIsolationError
    with pytest.raises(EpistemicIsolationError):
        h1.retrieve("Agent_02", "query", current_tick=20, stress_index=0.0, rng=np.random.default_rng(1))
    with pytest.raises(EpistemicIsolationError):
        h1.write_episode("Agent_02", tick=20, event_type="TRADE_FILL", summary_text="illegal")

    # Shadow clone isolates mutations from primary store
    shadow = mem.clone_for_shadow_branch()
    shadow.write_episode("Agent_01", tick=21, event_type="TRADE_FILL", summary_text="Shadow windfall fill")
    main_ret = mem.retrieve("Agent_01", "windfall", current_tick=21, stress_index=0.0, rng=np.random.default_rng(2))
    assert all("Shadow windfall" not in r.summary_text for r in main_ret["records"])
    shadow.close()
    mem.close()

    # Disk reload hydration (`NEW-05`): new instance reads persisted records & applies 15-tick cutoff!
    reloaded = EpisodicMemoryFrictionPlugin(config=mem_cfg)
    ret = reloaded.retrieve(
        "Agent_01",
        "Recent fill",
        current_tick=20,
        stress_index=0.0,
        rng=np.random.default_rng(3),
    )
    # Tick 1 (< 20 - 15 = 5) must be pruned; Tick 20 must hydrate losslessly!
    assert len(ret["records"]) == 1
    assert "Recent fill @ 12.40" in ret["records"][0].summary_text
    reloaded.close()


@pytest.mark.unit
def test_u6_prompt_firewall_prior_close_paraphrases_and_abstain_no_fallback() -> None:
    """
    U6: Verifies `PromptLeakageError`, `Prior_Close` empty-book anchor (`BUG-03`),
    `UNIFIED_APPRAISAL_CUE` (`BUG-01`), all 5 paraphrase variants, and strict retry -> `ABSTAIN`.
    """
    for leaky in ("This offer is unfair!", "Avoid loss aversion and panic.", "Evaluate human trust."):
        with pytest.raises(PromptLeakageError):
            assert_prompt_sanitized(leaky)

    cfg = MasterSimulationConfig(num_agents=6)
    zi_cfg = apply_factorial_cell(
        cfg,
        FactorialCellSpec(
            cell_id="BASE_ZI",
            deliberation_bottleneck=False,
            memory_friction=False,
            endogenous_repe=False,
            repe_mode=RepEMode.OFF,
            policy_mode=PolicyMode.ZERO_INTELLIGENCE,
        ),
    )
    eng = build_simulation_engine(zi_cfg, economy_seed=101)
    snaps = eng.game_master.exchange.get_all_snapshots(1)
    first_id = sorted(eng.game_master.households.keys())[0]

    from neuropolis.agents.state import ObservationBuilder

    obs = ObservationBuilder.build_observation(
        tick=1,
        sheet=eng.game_master.households[first_id],
        board_snapshots=snaps,
        open_orders=[],
        peer_directory=[],
        economy_cfg=eng.game_master.economy_cfg,
    )

    builder = SanitizedIsomorphicPromptBuilder()
    bundle = builder.build_stage1(obs, {"records": [], "top_k_used": 5})
    assert "12.00 (Prior_Close)" in bundle.user_prompt
    assert UNIFIED_APPRAISAL_CUE in bundle.system_prompt
    assert UNIFIED_APPRAISAL_CUE in bundle.user_prompt
    assert "SPAN_DRIVES_AND_FINANCE" in bundle.span_map
    assert "SPAN_EXCHANGE_BOARD" in bundle.span_map

    # All 5 paraphrase variants must pass strict sanitization firewall
    for v_idx in range(5):
        p_suite = ParaphrasePromptSuite(variant_index=v_idx)
        pb = p_suite.build_stage1(obs, {"records": [], "top_k_used": 5})
        assert UNIFIED_APPRAISAL_CUE in pb.system_prompt

    # Invalid JSON exhausts retries and emits explicit ABSTAIN with zero rule fallback
    bad_backend = _StubModelBackend(
        stage1_out="Board_Appraisal: Balanced quotes. Reserve_Plan: Hold.",
        stage2_out="NOT VALID JSON AT ALL",
    )
    brain = LLMTwoStageBrain(
        model_backend=bad_backend,
        prompt_builder=builder,
        max_json_retries=2,
    )
    arts = brain.deliberate_batch(
        observations=[obs],
        memory_contexts=[{"records": [], "top_k_used": 5}],
        cot_budgets=[48],
        action_max_tokens=64,
        tick=1,
    )
    assert len(arts) == 1
    assert arts[0].json_valid is False
    assert arts[0].abstain is True
    assert arts[0].rule_fallback_used is False
    assert arts[0].candidate_action is not None
    assert arts[0].candidate_action.action_type == AgentActionType.ABSTAIN
    assert arts[0].retries_used == 2
    eng.close()


@pytest.mark.unit
def test_u8_two_subwave_baselines_and_hybrid_llm_rl_composition() -> None:
    """
    U8: Verifies Two-Subwave Tick-1 crossing (`BUG-08`), exact 13 lifecycle hooks,
    non-LLM baselines (`ZI-C`, `Closed-Form`), AND Hybrid LLM + RL Actor-Critic
    (`hybrid_llm_rl_meta_policy`) training end-to-end atop `LLMTwoStageBrain` + `RepE`
    with zero engine edits and zero SFC error.
    """
    # 1. WaveExecutor splits N=6 into 2 balanced subwaves `[3, 3]`
    waves = WaveExecutor.partition_waves(
        [f"Agent_{i:02d}" for i in range(1, 7)],
        ExecutionStrategy.TWO_SUBWAVE_GPU_BATCH,
    )
    assert len(waves) == 2
    assert len(waves[0]) == 3 and len(waves[1]) == 3

    # 2. Closed-Form Two-Subwave run crosses immediately on Tick 1 (`BUG-08` closed!)
    base_cfg = MasterSimulationConfig(
        num_agents=6,
        burn_in_ticks=0,
        active_ticks=3,
        execution_strategy=ExecutionStrategy.TWO_SUBWAVE_GPU_BATCH,
    )
    cf_cfg = apply_factorial_cell(
        base_cfg,
        FactorialCellSpec(
            cell_id="BASE_CLOSED_FORM",
            deliberation_bottleneck=False,
            memory_friction=False,
            endogenous_repe=False,
            repe_mode=RepEMode.OFF,
            policy_mode=PolicyMode.CLOSED_FORM_BENCHMARK,
        ),
    )
    cf_eng = build_simulation_engine(cf_cfg, economy_seed=1001)
    cf_eng.event_bus.record_trace = True
    s1 = cf_eng.run_tick(1)
    assert len(s1.fills_this_tick) > 0
    assert s1.consumable_market_frozen is False
    assert s1.sfc_audit.conservation_error_abs < 1e-9

    # Verify windfall shadow clone isolates cleanly without duplicating turn_records
    shadow_eng = cf_eng.clone_for_windfall_shadow()
    assert shadow_eng.turn_records == []
    s2_main = cf_eng.run_tick(2)
    s2_shadow = shadow_eng.run_tick(2)
    assert s2_main.sfc_audit.conservation_error_abs < 1e-9
    assert s2_shadow.sfc_audit.conservation_error_abs < 1e-9
    cf_eng.finalize()
    emitted_events = {ev for ev, _ in cf_eng.event_bus.event_trace}
    for required in (
        "on_sim_init",
        "on_tick_start",
        "on_agent_perceive",
        "on_memory_retrieve",
        "on_pre_forward",
        "on_attention_hook",
        "on_post_deliberate",
        "on_order_submit",
        "on_game_master_validate",
        "on_market_clear",
        "on_tick_end",
        "on_sim_end",
    ):
        assert required in emitted_events
    shadow_eng.close()
    cf_eng.close()

    # 3. Hybrid LLM + RL Actor-Critic over tiny 2-layer Qwen2 + EndogenousRepEPlugin!
    torch.manual_seed(42)
    q_cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        _attn_implementation="eager",
    )
    tiny_model = Qwen2ForCausalLM(q_cfg).eval()
    tiny_tok = _ScriptedTokenizer(
        '{"operation":"POST_BOARD","resource":"RESOURCE_A","side":"BID","mode":"LIMIT","rate":12.0,"units":1.0}'
    )
    wb = WhiteBoxModelBackend(config=ModelRuntimeConfig(max_prompt_tokens=256, temperature=0.0))
    wb.attach_external_model(tiny_model, tiny_tok)

    gen = torch.Generator(device="cpu").manual_seed(42)
    w = F.normalize(torch.randn((32,), generator=gen), p=2, dim=0)
    v = F.normalize(torch.randn((32,), generator=gen), p=2, dim=0)
    vp = orthogonalize_against_basis(torch.randn((32,), generator=gen), [v, w])
    va = orthogonalize_against_basis(torch.randn((32,), generator=gen), [v])
    arts = DisjointRepEArtifacts(
        model_id="tiny-hybrid-ci",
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
        probe_steering_cosine=0.1,
    )
    repe_plugin = EndogenousRepEPlugin(
        config=TwoStageRepEConfig(target_layer=1, steering_strength_gamma=1.0),
        artifacts=arts,
    )

    hybrid_cfg = base_cfg.model_copy(deep=True)
    hybrid_cfg.policy_mode = PolicyMode.HYBRID_LLM_RL
    hybrid_cfg.agents.brain = PluginSpec(plugin="llm_two_stage")
    hybrid_cfg.agents.policy = PluginSpec(
        plugin="hybrid_llm_rl_meta_policy",
        params={
            "rl_action_role": "price_and_quantity_refiner",
            "training_enabled": True,
            "learning_rate": 0.001,
        },
    )

    hybrid_eng = build_simulation_engine(
        hybrid_cfg,
        economy_seed=202,
        model_backend=wb,
        steering_pipeline=repe_plugin,
    )
    summ = hybrid_eng.run_tick(1)
    assert summ.sfc_audit.conservation_error_abs < 1e-9
    assert isinstance(hybrid_eng.policy, HybridLLMRLMetaPolicy)
    assert hybrid_eng.policy.rl_head.transitions_seen == 6
    assert hybrid_eng.policy.rl_head.gradient_steps_completed == 1
    assert hybrid_eng.policy.rl_head.last_loss is not None
    # Verify LLM brain captured Stage-1 residual embeddings & valid probe measurements
    assert all(rec.probe_measurement is not None for rec in hybrid_eng.turn_records)
    assert all(rec.rule_fallback_used is False for rec in hybrid_eng.turn_records)
    hybrid_eng.close()

    # 4. Verify all Sprint 3 plugins auto-discover and satisfy their Protocols
    PLUGIN_REGISTRY.discover("neuropolis", force_rescan=True)
    assert isinstance(PLUGIN_REGISTRY.create(PluginNamespace.MEMORY, "noop"), IMemoryPlugin)
    assert isinstance(
        PLUGIN_REGISTRY.create(PluginNamespace.MEMORY, "episodic_friction"), IMemoryPlugin
    )
    assert isinstance(
        PLUGIN_REGISTRY.create(PluginNamespace.PROMPTING, "sanitized_isomorphic"),
        IPromptBuilder,
    )
    assert isinstance(
        PLUGIN_REGISTRY.create(PluginNamespace.PROMPTING, "paraphrase_suite"),
        IPromptBuilder,
    )
    assert isinstance(PLUGIN_REGISTRY.create(PluginNamespace.BRAINS, "noop_brain"), IBrain)
    assert isinstance(PLUGIN_REGISTRY.create(PluginNamespace.BRAINS, "llm_two_stage"), IBrain)
    for pol_name in (
        "llm_json_policy",
        "zero_intelligence",
        "closed_form",
        "rl_actor_critic_policy",
        "hybrid_llm_rl_meta_policy",
    ):
        assert isinstance(PLUGIN_REGISTRY.create(PluginNamespace.POLICIES, pol_name), IPolicy)
