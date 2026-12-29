"""
Lightweight Dependency Injection Container (`AppContainer`) & Single-Source YAML Loader.

Supports clean deep-merging of `configs/master_config.yaml` with hardware profiles
(`configs/profiles/local_rtx3050.yaml` or `configs/profiles/cloud_kaggle_t4x2.yaml`),
strict Pydantic v2 validation, deterministic factorial-cell rewiring, and lazy plugin
resolution across all 8 subsystems without hardcoding concrete plugin classes.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import yaml

from neuropolis.core.contracts import (
    FactorialCellSpec,
    MasterSimulationConfig,
    PluginSpec,
    PolicyMode,
    RepEMode,
    SteeringExecutionMode,
)
from neuropolis.core.protocols import IExtensionMiddleware
from neuropolis.core.registry import PLUGIN_REGISTRY, PluginNamespace, PluginRegistry
from neuropolis.core.seed_bundle import SeedBundle
from neuropolis.hooks.event_bus import LifecycleEventBus


def deep_merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merges `override` onto a deep copy of `base` without mutating inputs."""
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(val, dict)
        ):
            merged[key] = deep_merge_dicts(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def load_master_config(
    base_config_path: str | Path,
    profile_config_path: Optional[str | Path] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> MasterSimulationConfig:
    """
    Loads `master_config.yaml`, merges an optional hardware profile YAML and CLI dict
    overrides, and strictly validates via `MasterSimulationConfig` (`extra='forbid'`).
    """
    with open(base_config_path, "r", encoding="utf-8") as fh:
        raw_base = yaml.safe_load(fh) or {}
    if not isinstance(raw_base, dict):
        raise ValueError(f"Base config '{base_config_path}' must parse to a YAML mapping.")

    merged = raw_base
    if profile_config_path is not None:
        with open(profile_config_path, "r", encoding="utf-8") as pfh:
            raw_profile = yaml.safe_load(pfh) or {}
        if not isinstance(raw_profile, dict):
            raise ValueError(
                f"Profile config '{profile_config_path}' must parse to a YAML mapping."
            )
        merged = deep_merge_dicts(merged, raw_profile)

    if overrides:
        merged = deep_merge_dicts(merged, overrides)

    return MasterSimulationConfig(**merged)


def apply_factorial_cell(
    base_cfg: MasterSimulationConfig,
    cell_spec: FactorialCellSpec,
) -> MasterSimulationConfig:
    """
    Returns a deep-copied `MasterSimulationConfig` cleanly rewired to `cell_spec`:
      - Factor A (`deliberation_bottleneck`): `bounded_deliberation` vs. `noop`.
      - Factor B (`memory_friction`): `episodic_friction` enabled vs. `enabled=False`.
      - Factor C (`endogenous_repe` & `repe_mode`): updates RepE / control plugin mode or `noop`.
      - `policy_mode`: switches Brain/Policy plugins (`llm_two_stage` + `llm_json_policy`
        vs. `noop_brain` + `zero_intelligence` / `closed_form`).
    """
    cfg = base_cfg.model_copy(deep=True)
    cfg.factorial_cell = cell_spec.model_copy(deep=True)
    cfg.policy_mode = cell_spec.policy_mode

    # Factor A: Deliberation Budget
    delib_params = dict(cfg.deliberation.params)
    delib_params["enabled"] = bool(cell_spec.deliberation_bottleneck)
    cfg.deliberation = PluginSpec(
        plugin="bounded_deliberation" if cell_spec.deliberation_bottleneck else "noop",
        enabled=bool(cell_spec.deliberation_bottleneck),
        params=delib_params,
    )

    # Factor B: Memory Friction
    cfg.memory.params.enabled = bool(cell_spec.memory_friction)

    # Factor C: Endogenous RepE & Matched Controls
    if not cell_spec.endogenous_repe or cell_spec.repe_mode == RepEMode.OFF:
        cfg.attention_steering.plugins = [
            PluginSpec(plugin="noop", execution_mode=SteeringExecutionMode.OFF)
        ]
    else:
        existing_repe_params: Dict[str, Any] = {}
        for pspec in cfg.attention_steering.plugins:
            if pspec.plugin in ("repe", "controls"):
                existing_repe_params = dict(pspec.params)
                break
        existing_repe_params["enabled"] = True
        existing_repe_params["mode"] = cell_spec.repe_mode.value

        v32_action_modes = (
            RepEMode.ACTION_REJECT,
            RepEMode.ACTION_REJECT_ORTH,
            RepEMode.OUTER_POLICY_CONTROLLED,
        )
        if cell_spec.repe_mode not in v32_action_modes:
            # Guard against v3.2 multi-layer action profile leaking into v3.1 appraisal/control arms
            existing_repe_params["vector_key"] = "appraisal"
            existing_repe_params["steering_layers"] = None

        target_plugin = (
            "repe"
            if cell_spec.repe_mode in (RepEMode.ENDOGENOUS_PROBE_GATED, *v32_action_modes)
            else "controls"
        )
        cfg.attention_steering.plugins = [
            PluginSpec(
                plugin=target_plugin,
                enabled=True,
                execution_mode=SteeringExecutionMode.LIVE_STEER,
                params=existing_repe_params,
            )
        ]


    # Brain & Policy Switching
    if cell_spec.policy_mode == PolicyMode.ZERO_INTELLIGENCE:
        cfg.agents.brain = PluginSpec(plugin="noop_brain")
        cfg.agents.policy = PluginSpec(plugin="zero_intelligence")
    elif cell_spec.policy_mode == PolicyMode.CLOSED_FORM_BENCHMARK:
        cfg.agents.brain = PluginSpec(plugin="noop_brain")
        cfg.agents.policy = PluginSpec(plugin="closed_form")
    elif cell_spec.policy_mode == PolicyMode.LLM_AGENT:
        if cfg.agents.brain.plugin == "noop_brain":
            cfg.agents.brain = PluginSpec(plugin="llm_two_stage")
        if cfg.agents.policy.plugin in ("zero_intelligence", "closed_form"):
            cfg.agents.policy = PluginSpec(plugin="llm_json_policy")

    return MasterSimulationConfig(**cfg.model_dump())


class AppContainer:
    """
    Lightweight Dependency Injection container wiring all 8 Neuropolis v3 subsystems
    purely through `PluginRegistry` and `MasterSimulationConfig`.
    """

    def __init__(
        self,
        config: MasterSimulationConfig,
        *,
        economy_seed: Optional[int] = None,
        registry: Optional[PluginRegistry] = None,
        event_bus: Optional[LifecycleEventBus] = None,
        auto_discover: bool = True,
    ) -> None:
        self.config = config
        self.registry = registry if registry is not None else PLUGIN_REGISTRY
        if auto_discover:
            self.registry.discover("neuropolis")
        self.event_bus = event_bus if event_bus is not None else LifecycleEventBus()
        eff_seed = economy_seed if economy_seed is not None else config.master_seed
        self.seed_bundle = SeedBundle.from_economy_seed(
            master_seed=config.master_seed,
            economy_seed=eff_seed,
        )
        self._singletons: Dict[str, Any] = {}
        self._extensions: List[IExtensionMiddleware] = []

    def resolve_plugin(
        self,
        namespace: PluginNamespace,
        spec: PluginSpec,
        **extra_kwargs: Any,
    ) -> Any:
        """Instantiates a plugin from `PluginSpec`, resolving disabled specs to `noop`."""
        if not spec.enabled:
            return self.registry.create(namespace, "noop")
        merged_kwargs: Dict[str, Any] = dict(spec.params)
        if spec.execution_mode is not None:
            merged_kwargs["execution_mode"] = spec.execution_mode.value
        merged_kwargs.update(extra_kwargs)
        return self.registry.create(namespace, spec.plugin, **merged_kwargs)

    def resolve_plugin_list(
        self,
        namespace: PluginNamespace,
        specs: Sequence[PluginSpec],
        **extra_kwargs: Any,
    ) -> List[Any]:
        """Instantiates an ordered stack of enabled plugins (falls back to `[noop]`)."""
        instances = [
            self.resolve_plugin(namespace, spec, **extra_kwargs)
            for spec in specs
            if spec.enabled
        ]
        if not instances and self.registry.has(namespace, "noop"):
            return [self.registry.create(namespace, "noop")]
        return instances

    def wire_extensions(self) -> List[IExtensionMiddleware]:
        """Resolves all configured extension plugins and registers them on `event_bus`."""
        if self._extensions:
            return list(self._extensions)
        resolved = self.resolve_plugin_list(
            PluginNamespace.EXTENSIONS, self.config.extensions
        )
        for ext in resolved:
            if not isinstance(ext, IExtensionMiddleware):
                raise TypeError(
                    f"Extension '{type(ext).__name__}' does not satisfy IExtensionMiddleware."
                )
            self.event_bus.register_extension(ext)
            self._extensions.append(ext)
        return list(self._extensions)

    def get_or_build(self, cache_key: str, factory_fn: Any) -> Any:
        if cache_key not in self._singletons:
            self._singletons[cache_key] = factory_fn()
        return self._singletons[cache_key]

    def describe_wiring(self) -> Dict[str, Any]:
        """Emits an immutable manifest snapshot of the declarative container wiring."""
        return {
            "experiment_id": self.config.experiment_id,
            "profile_name": self.config.profile_name,
            "economy_seed": self.seed_bundle.economy_seed,
            "factorial_cell_id": self.config.factorial_cell.cell_id,
            "execution_strategy": self.config.execution_strategy.value,
            "models": {
                "backend_type": self.config.models.backend_type.value,
                "plugin": self.config.models.plugin,
                "model_id": self.config.models.params.model_id,
            },
            "attention_steering": [
                {
                    "plugin": p.plugin,
                    "enabled": p.enabled,
                    "execution_mode": p.execution_mode.value if p.execution_mode else None,
                }
                for p in self.config.attention_steering.plugins
            ],
            "deliberation": self.config.deliberation.plugin,
            "memory": {
                "plugin": self.config.memory.plugin,
                "storage": self.config.memory.storage_backend,
            },
            "prompting": self.config.prompting.plugin,
            "agents": {
                "brain": self.config.agents.brain.plugin,
                "policy": self.config.agents.policy.plugin,
            },
            "economics": {
                "population": self.config.economics.population_plugin,
                "market": self.config.economics.market_plugin,
                "institutions": [i.plugin for i in self.config.economics.institutions if i.enabled],
                "shock": self.config.economics.shock.plugin,
            },
            "extensions": [e.plugin for e in self.config.extensions if e.enabled],
            "registered_namespaces": self.registry.list_plugins(),
        }
