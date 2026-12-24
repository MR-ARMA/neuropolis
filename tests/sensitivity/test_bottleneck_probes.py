"""
Fast (<1s CPU) Counterfactual Sensitivity Probe (`P6`) for Domain-General Cognitive
Bottlenecks (Factor A Bounded Deliberation & Factor B Episodic Memory Friction) plus
regression verification for `NEW-04` (`stress_activation_threshold`).
"""

from __future__ import annotations

import numpy as np
import pytest

from neuropolis.agents.deliberation_budget import (
    BoundedDeliberationPlugin,
    NoOpDeliberationPlugin,
)
from neuropolis.core.contracts import (
    DeliberationBottleneckConfig,
    MemoryFrictionConfig,
    NeedsState,
)
from neuropolis.memory.episodic_friction import EpisodicMemoryFrictionPlugin


@pytest.mark.sensitivity
def test_p6_deliberation_and_memory_friction_monotonic_stress_and_thresholds() -> None:
    """
    P6:
      - Factor A: `cot_max_tokens` compresses strictly monotonically (`72 -> 24`) as
        stress rises while `action_json_max_tokens` stays strictly invariant (`96`).
      - Factor B: `top_k` contracts (`5 -> 2`) and retrieval ranking variability increases
        strictly under stress `S = 0.95` vs calm `S = 0.0`.
      - `NEW-04`: Both Factors A & B stay strictly inactive when `stress <= threshold`.
    """
    # 1. Factor A: Bounded Deliberation Budget vs. NoOp
    delib_cfg = DeliberationBottleneckConfig(
        enabled=True,
        stress_activation_threshold=0.0,
        cot_max_tokens_calm=72,
        cot_min_tokens_stressed=24,
        stress_decay_steepness=3.5,
        action_json_max_tokens=96,
    )
    delib_on = BoundedDeliberationPlugin(config=delib_cfg)
    delib_off = NoOpDeliberationPlugin(config=delib_cfg)

    alloc_calm = delib_on.compute_allocation(NeedsState(health=1.0, composite_stress=0.0))
    alloc_mid = delib_on.compute_allocation(NeedsState(health=0.8, composite_stress=0.45))
    alloc_high = delib_on.compute_allocation(NeedsState(health=0.35, composite_stress=0.95))
    alloc_noop = delib_off.compute_allocation(NeedsState(health=0.35, composite_stress=0.95))

    assert alloc_calm["cot_max_tokens"] == 72
    assert alloc_calm["cot_max_tokens"] > alloc_mid["cot_max_tokens"] > alloc_high["cot_max_tokens"]
    assert alloc_high["cot_max_tokens"] >= 24
    # Action JSON budget MUST remain strictly invariant to stress
    assert alloc_calm["action_json_max_tokens"] == 96
    assert alloc_mid["action_json_max_tokens"] == 96
    assert alloc_high["action_json_max_tokens"] == 96
    # NoOp stays strictly at full calm budget even under severe stress
    assert alloc_noop["cot_max_tokens"] == 72

    # NEW-04 Threshold test for Factor A
    delib_thresh = BoundedDeliberationPlugin(
        config=DeliberationBottleneckConfig(
            enabled=True,
            stress_activation_threshold=0.35,
            cot_max_tokens_calm=72,
            cot_min_tokens_stressed=24,
        )
    )
    below_t = delib_thresh.compute_allocation(NeedsState(health=1.0, composite_stress=0.30))
    above_t = delib_thresh.compute_allocation(NeedsState(health=1.0, composite_stress=0.85))
    assert below_t["cot_max_tokens"] == 72
    assert above_t["cot_max_tokens"] < 40

    # 2. Factor B: Episodic Memory Friction Top-K & Retrieval Noise Dispersion
    mem_cfg = MemoryFrictionConfig(
        enabled=True,
        stress_activation_threshold=0.0,
        top_k_calm=5,
        top_k_stressed=2,
        similarity_noise_sigma_max=0.35,
    )
    mem = EpisodicMemoryFrictionPlugin(config=mem_cfg)
    for i in range(10):
        mem.write_episode(
            owner_id="Agent_01",
            tick=i + 1,
            event_type="TRADE_FILL",
            summary_text=f"[C{i + 1:03d}] Fill BID RESOURCE_A 1.0@{11.0 + 0.3 * i:.2f} Peer=Agent_{(i % 4) + 2:02d}",
            salience_score=1.0 + 0.05 * i,
        )

    calm_sets = []
    stressed_sets = []
    for trial in range(15):
        r_calm = mem.retrieve(
            "Agent_01",
            "Fill BID RESOURCE_A 12.20",
            current_tick=11,
            stress_index=0.0,
            rng=np.random.default_rng(100 + trial),
        )
        r_stress = mem.retrieve(
            "Agent_01",
            "Fill BID RESOURCE_A 12.20",
            current_tick=11,
            stress_index=0.95,
            rng=np.random.default_rng(200 + trial),
        )
        assert r_calm["top_k_used"] == 5
        assert len(r_calm["records"]) == 5
        assert r_calm["noise_sigma_used"] == 0.0

        assert r_stress["top_k_used"] == 2
        assert len(r_stress["records"]) == 2
        assert r_stress["noise_sigma_used"] > 0.30

        calm_sets.append(tuple(r.mem_id for r in r_calm["records"]))
        stressed_sets.append(tuple(r.mem_id for r in r_stress["records"]))

    # Calm retrieval is 100% deterministic (1 unique ranking); stressed retrieval exhibits noise dispersion!
    assert len(set(calm_sets)) == 1
    assert len(set(stressed_sets)) > 1
    mem.close()

    # NEW-04 Threshold test for Factor B
    mem_thresh = EpisodicMemoryFrictionPlugin(
        config=MemoryFrictionConfig(
            enabled=True,
            stress_activation_threshold=0.40,
            top_k_calm=5,
            top_k_stressed=2,
            similarity_noise_sigma_max=0.35,
        )
    )
    k_below, sig_below = mem_thresh.compute_effective_top_k_and_sigma(0.35)
    k_above, sig_above = mem_thresh.compute_effective_top_k_and_sigma(0.95)
    assert k_below == 5 and sig_below == 0.0
    assert k_above == 2 and sig_above > 0.30
    mem_thresh.close()
