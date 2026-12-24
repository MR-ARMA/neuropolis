"""
Unit Tests U1 & U2 + Core Spine Contract Verification.

  - U1: Auto-discovery of built-in plugins AND isolated drop-in `.py` plugin files
        without modifying `PLUGIN_REGISTRY` destructively.
  - U2: `NoOpExtension` strict zero-overhead identity across all 13 `LifecycleEvent` hooks.
  - Spine: Master YAML + hardware profile strict `extra='forbid'` merging, JSON-safe YAML
           round-trip, factorial cell rewiring (`C000..C111`, all 4 matched controls,
           and non-LLM baselines), and 6-stream CRN `SeedBundle` isolation/cloning.
"""

from __future__ import annotations

import copy
from pathlib import Path
import sys
from typing import Any, Dict, List
import pytest
from pydantic import ValidationError
import yaml

from neuropolis.core.container import (
    AppContainer,
    apply_factorial_cell,
    load_master_config,
)
from neuropolis.core.contracts import (
    BackendType,
    FactorialCellSpec,
    LifecycleEvent,
    MasterSimulationConfig,
    PolicyMode,
    RepEMode,
)
from neuropolis.core.protocols import IExtensionMiddleware, IPlugin
from neuropolis.core.registry import (
    PLUGIN_REGISTRY,
    PluginNamespace,
    PluginNotFoundError,
    PluginRegistrationError,
    PluginRegistry,
)
from neuropolis.core.seed_bundle import SeedBundle
from neuropolis.hooks.event_bus import LifecycleEventBus, UnknownLifecycleEventError


REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.unit
def test_u1_registry_auto_discovery_and_drop_in_plugin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    U1: Verifies built-in auto-discovery on global `PLUGIN_REGISTRY` AND tests dropping
    a brand-new `.py` plugin into a temporary package using an isolated `PluginRegistry`.
    """
    PLUGIN_REGISTRY.discover("neuropolis")
    assert PLUGIN_REGISTRY.has(PluginNamespace.EXTENSIONS, "noop")
    noop_ext = PLUGIN_REGISTRY.create(PluginNamespace.EXTENSIONS, "noop")
    assert isinstance(noop_ext, IPlugin)
    assert isinstance(noop_ext, IExtensionMiddleware)

    # Isolated drop-in package discovery (zero mutation of global PLUGIN_REGISTRY)
    isolated_registry = PluginRegistry()
    pkg_name = "neuropolis_temp_dropin_u1"
    pkg_dir = tmp_path / pkg_name
    sub_dir = pkg_dir / "custom_steering"
    sub_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (sub_dir / "__init__.py").write_text("", encoding="utf-8")

    # Expose isolated registry inside a helper module so the dropped-in file registers into it
    (pkg_dir / "reg_holder.py").write_text(
        "from neuropolis.core.registry import PluginRegistry\n"
        "LOCAL_REG = PluginRegistry()\n",
        encoding="utf-8",
    )
    (sub_dir / "my_dropin_plugin.py").write_text(
        "from typing import Any, Dict\n"
        "from neuropolis.core.registry import PluginNamespace, register_plugin\n"
        f"from {pkg_name}.reg_holder import LOCAL_REG\n\n"
        "@register_plugin(PluginNamespace.ATTENTION_STEERING, 'my_dropin', registry=LOCAL_REG)\n"
        "class MyDropInPlugin:\n"
        "    plugin_name = 'my_dropin'\n"
        "    plugin_version = '0.1.0'\n"
        "    def __init__(self, gain: float = 1.0) -> None:\n"
        "        self.gain = gain\n"
        "    def describe(self) -> Dict[str, Any]:\n"
        "        return {'plugin': self.plugin_name, 'gain': self.gain}\n",
        encoding="utf-8",
    )

    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        discovered = isolated_registry.discover(pkg_name)
        assert f"{pkg_name}.custom_steering.my_dropin_plugin" in discovered

        holder_mod = sys.modules[f"{pkg_name}.reg_holder"]
        local_reg: PluginRegistry = holder_mod.LOCAL_REG
        assert local_reg.has(PluginNamespace.ATTENTION_STEERING, "my_dropin")

        inst = local_reg.create(PluginNamespace.ATTENTION_STEERING, "my_dropin", gain=2.5)
        assert isinstance(inst, IPlugin)
        assert inst.describe() == {"plugin": "my_dropin", "gain": 2.5}

        # Duplicate registration without override=True must fail loudly
        class _Collision:
            pass

        with pytest.raises(PluginRegistrationError):
            local_reg.register(PluginNamespace.ATTENTION_STEERING, "my_dropin", _Collision)

        # Missing plugin lookup must fail loudly with PluginNotFoundError
        with pytest.raises(PluginNotFoundError):
            local_reg.get(PluginNamespace.ATTENTION_STEERING, "nonexistent_plugin")
    finally:
        for mod_key in list(sys.modules.keys()):
            if mod_key == pkg_name or mod_key.startswith(f"{pkg_name}."):
                sys.modules.pop(mod_key, None)


@pytest.mark.unit
def test_u2_noop_extension_and_event_bus_identity() -> None:
    """
    U2: Verifies `NoOpExtension` subscribes to 0 hooks and leaves payloads across all
    13 `LifecycleEvent` hooks bit-identical to running without extensions.
    """
    cfg = MasterSimulationConfig()
    container = AppContainer(config=cfg, economy_seed=1001)
    wired = container.wire_extensions()

    assert len(wired) == 1
    assert wired[0].plugin_name == "noop"
    assert container.event_bus.subscriber_count() == 0

    baseline_payload: Dict[str, Any] = {
        "tick": 1,
        "cash": 100.0,
        "nested": {"fills": [1, 2, 3]},
    }
    payload_copy = copy.deepcopy(baseline_payload)

    for ev in LifecycleEvent:
        container.event_bus.emit(ev, payload_copy)

    assert payload_copy == baseline_payload

    # Verify deterministic priority ordering & unknown event rejection on LifecycleEventBus
    bus = LifecycleEventBus(record_trace=True)
    call_order: List[str] = []

    def _cb_late(p: Dict[str, Any]) -> None:
        call_order.append("p200")

    def _cb_early(p: Dict[str, Any]) -> None:
        call_order.append("p10")

    def _cb_tie(p: Dict[str, Any]) -> None:
        call_order.append("p10_second")

    bus.subscribe(LifecycleEvent.ON_TICK_START, _cb_late, priority=200)
    bus.subscribe(LifecycleEvent.ON_TICK_START, _cb_early, priority=10)
    bus.subscribe("on_tick_start", _cb_tie, priority=10)
    bus.emit(LifecycleEvent.ON_TICK_START, {"tick": 1})

    assert call_order == ["p10", "p10_second", "p200"]
    assert bus.event_trace == [("on_tick_start", 3)]

    bus.unsubscribe(LifecycleEvent.ON_TICK_START, _cb_early)
    assert bus.subscriber_count(LifecycleEvent.ON_TICK_START) == 2

    with pytest.raises(UnknownLifecycleEventError):
        bus.emit("on_nonexistent_hook", {})


@pytest.mark.unit
def test_master_config_and_profiles_strict_validation() -> None:
    """Validates master_config.yaml merged with both local_rtx3050 and cloud_kaggle_t4x2 profiles."""
    base_path = REPO_ROOT / "configs" / "master_config.yaml"
    local_path = REPO_ROOT / "configs" / "profiles" / "local_rtx3050.yaml"
    cloud_path = REPO_ROOT / "configs" / "profiles" / "cloud_kaggle_t4x2.yaml"

    cfg_local = load_master_config(base_path, profile_config_path=local_path)
    cfg_cloud = load_master_config(base_path, profile_config_path=cloud_path)

    assert cfg_local.profile_name == "local_rtx3050"
    assert cfg_local.models.backend_type == BackendType.WHITE_BOX
    assert cfg_local.models.params.model_id == "Qwen/Qwen2.5-3B-Instruct"
    assert cfg_local.num_agents == 6

    assert cfg_cloud.profile_name == "cloud_kaggle_t4x2"
    assert cfg_cloud.models.params.model_id == "Qwen/Qwen2.5-7B-Instruct"
    assert cfg_cloud.evaluation.stats.num_economy_seeds_m == 30

    # Verify JSON-safe YAML serialization never raises RepresenterError
    yaml_str = yaml.safe_dump(cfg_local.model_dump(mode="json"), sort_keys=False)
    reloaded = MasterSimulationConfig(**yaml.safe_load(yaml_str))
    assert reloaded.model_dump(mode="json") == cfg_local.model_dump(mode="json")

    # Verify strict `extra='forbid'` rejects typos loudly
    with pytest.raises(ValidationError):
        load_master_config(base_path, overrides={"nonexistent_typo_key": 123})


@pytest.mark.unit
def test_apply_factorial_cell_rewires_all_arms() -> None:
    """Verifies clean declarative rewiring across C000, C111, all 4 matched controls, and baselines."""
    base_cfg = load_master_config(REPO_ROOT / "configs" / "master_config.yaml")

    c000 = apply_factorial_cell(
        base_cfg,
        FactorialCellSpec(
            cell_id="C000",
            deliberation_bottleneck=False,
            memory_friction=False,
            endogenous_repe=False,
            repe_mode=RepEMode.OFF,
            policy_mode=PolicyMode.LLM_AGENT,
        ),
    )
    assert c000.deliberation.plugin == "noop"
    assert c000.memory.params.enabled is False
    assert c000.attention_steering.plugins[0].plugin == "noop"
    assert c000.agents.brain.plugin == "llm_two_stage"
    assert c000.agents.policy.plugin == "llm_json_policy"

    for cid, mode in (
        ("CTRL_PLACEBO_VEC", RepEMode.PLACEBO_RANDOM_VECTOR),
        ("CTRL_ADJACENT_CONCEPT", RepEMode.ADJACENT_CONCEPT),
        ("CTRL_SIGN_FLIP", RepEMode.SIGN_FLIP),
        ("CTRL_SHUFFLED_LAMBDA", RepEMode.SHUFFLED_LAMBDA),
    ):
        ctrl_cfg = apply_factorial_cell(
            base_cfg,
            FactorialCellSpec(
                cell_id=cid,
                deliberation_bottleneck=True,
                memory_friction=True,
                endogenous_repe=True,
                repe_mode=mode,
                policy_mode=PolicyMode.LLM_AGENT,
            ),
        )
        assert ctrl_cfg.attention_steering.plugins[0].plugin == "controls"
        assert ctrl_cfg.attention_steering.plugins[0].params["mode"] == mode.value

    zi_cfg = apply_factorial_cell(
        base_cfg,
        FactorialCellSpec(
            cell_id="BASE_ZERO_INTELLIGENCE",
            deliberation_bottleneck=False,
            memory_friction=False,
            endogenous_repe=False,
            repe_mode=RepEMode.OFF,
            policy_mode=PolicyMode.ZERO_INTELLIGENCE,
        ),
    )
    assert zi_cfg.agents.brain.plugin == "noop_brain"
    assert zi_cfg.agents.policy.plugin == "zero_intelligence"


@pytest.mark.unit
def test_seed_bundle_isolation_and_clone_determinism() -> None:
    """Verifies 6-stream RNG isolation, exact CRN cloning, and batch-invariant turn sub-seeds."""
    sb1 = SeedBundle.from_economy_seed(master_seed=42, economy_seed=1001)
    sb2 = SeedBundle.from_economy_seed(master_seed=42, economy_seed=1001)

    # Drawing from `population` must NOT perturb `arrival_order`
    _ = sb1.population.random(100)
    assert sb1.arrival_order.random(5).tolist() == sb2.arrival_order.random(5).tolist()

    # Exact bit-state clone for windfall shadow fork
    sb_clone = sb1.clone()
    assert sb1.memory_noise.normal(size=8).tolist() == sb_clone.memory_noise.normal(size=8).tolist()

    # Batch-size-invariant turn sub-seeds
    s_a = sb1.derive_turn_subseed(tick=3, agent_id="Agent_02", stage="stage1", retry_idx=0)
    s_b = sb2.derive_turn_subseed(tick=3, agent_id="Agent_02", stage="stage1", retry_idx=0)
    s_c = sb1.derive_turn_subseed(tick=3, agent_id="Agent_03", stage="stage1", retry_idx=0)
    assert s_a == s_b
    assert s_a != s_c
