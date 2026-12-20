"""
Factor A: Domain-General Bounded Deliberation Budget (`bounded_deliberation` & `noop`).

Compresses `max_tokens` STRICTLY on Stage-1 hidden CoT reasoning under high physiological
and liquidity stress while keeping `action_json_max_tokens` strictly invariant to stress.
Closes `NEW-04` by strictly enforcing `config.stress_activation_threshold`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

from neuropolis.core.contracts import DeliberationBottleneckConfig, NeedsState
from neuropolis.core.registry import PluginNamespace, register_plugin


@register_plugin(PluginNamespace.DELIBERATION, "noop")
class NoOpDeliberationPlugin:
    """Identity deliberation controller allocating full calm CoT budget regardless of stress."""

    plugin_name: str = "noop"
    plugin_version: str = "3.0.0"

    def __init__(
        self,
        config: Optional[DeliberationBottleneckConfig] = None,
        **params: Any,
    ) -> None:
        if config is not None:
            self.config = config.model_copy(update={"enabled": False})
        else:
            clean = dict(params)
            clean["enabled"] = False
            self.config = DeliberationBottleneckConfig(**clean)

    def compute_allocation(self, needs: NeedsState) -> Dict[str, Any]:
        return {
            "cot_max_tokens": int(self.config.cot_max_tokens_calm),
            "action_json_max_tokens": int(self.config.action_json_max_tokens),
            "stress_input": round(max(0.0, min(1.0, float(needs.composite_stress))), 6),
            "health_input": round(max(0.0, min(1.0, float(needs.health))), 6),
            "effective_load": 0.0,
            "bottleneck_enabled": False,
            "compression_ratio": 1.0,
        }

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "cot_max_tokens_calm": self.config.cot_max_tokens_calm,
            "action_json_max_tokens": self.config.action_json_max_tokens,
        }


@register_plugin(PluginNamespace.DELIBERATION, "bounded_deliberation")
class BoundedDeliberationPlugin:
    """Factor A exponential CoT budget compressor implementing `IDeliberationController`."""

    plugin_name: str = "bounded_deliberation"
    plugin_version: str = "3.0.0"

    def __init__(
        self,
        config: Optional[DeliberationBottleneckConfig] = None,
        **params: Any,
    ) -> None:
        self.config: DeliberationBottleneckConfig = (
            config if config is not None else DeliberationBottleneckConfig(**params)
        )

    def compute_allocation(self, needs: NeedsState) -> Dict[str, Any]:
        stress = max(0.0, min(1.0, float(needs.composite_stress)))
        health = max(0.0, min(1.0, float(needs.health)))
        b_max = int(self.config.cot_max_tokens_calm)
        b_min = int(self.config.cot_min_tokens_stressed)
        action_budget = int(self.config.action_json_max_tokens)

        if not self.config.enabled:
            return {
                "cot_max_tokens": b_max,
                "action_json_max_tokens": action_budget,
                "stress_input": round(stress, 6),
                "health_input": round(health, 6),
                "effective_load": 0.0,
                "bottleneck_enabled": False,
                "compression_ratio": 1.0,
            }

        health_load_addon = 0.25 * max(0.0, 0.50 - health) / 0.50
        s_raw = max(0.0, min(1.0, stress + health_load_addon))
        thresh = max(0.0, min(0.999, float(self.config.stress_activation_threshold)))

        if s_raw <= thresh:
            return {
                "cot_max_tokens": b_max,
                "action_json_max_tokens": action_budget,
                "stress_input": round(stress, 6),
                "health_input": round(health, 6),
                "effective_load": 0.0,
                "bottleneck_enabled": True,
                "compression_ratio": 1.0,
            }

        s_eff = max(0.0, min(1.0, (s_raw - thresh) / max(1e-6, 1.0 - thresh)))
        decay = math.exp(-float(self.config.stress_decay_steepness) * s_eff)
        raw_budget = b_min + (b_max - b_min) * decay
        cot_tokens = max(b_min, min(b_max, int(math.floor(raw_budget))))
        comp_ratio = round(cot_tokens / max(1.0, float(b_max)), 4)

        return {
            "cot_max_tokens": cot_tokens,
            "action_json_max_tokens": action_budget,
            "stress_input": round(stress, 6),
            "health_input": round(health, 6),
            "effective_load": round(s_eff, 6),
            "bottleneck_enabled": True,
            "compression_ratio": comp_ratio,
        }

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "enabled": self.config.enabled,
            "stress_activation_threshold": self.config.stress_activation_threshold,
            "cot_max_tokens_calm": self.config.cot_max_tokens_calm,
            "cot_min_tokens_stressed": self.config.cot_min_tokens_stressed,
            "action_json_max_tokens": self.config.action_json_max_tokens,
        }
