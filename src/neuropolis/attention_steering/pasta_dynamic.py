"""
Dynamic PASTA — State-Coupled Attention Narrowing Plugin (`pasta_dynamic`).

Continuously couples PASTA downscaling factor to each agent's endogenous stress
`S_{i,t} in [0, 1]` via `alpha_pasta(S) = clip(exp(-omega * S), alpha_min, 1.0)`.
At `S == 0.0`, `alpha_pasta == 1.0` (`ln(alpha) == 0.0`), guaranteeing bit-identity
to unsteered attention under calm conditions.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

from neuropolis.attention_steering.pasta import PASTASteeringPlugin
from neuropolis.core.registry import PluginNamespace, register_plugin


@register_plugin(PluginNamespace.ATTENTION_STEERING, "pasta_dynamic")
class DynamicPASTASteeringPlugin(PASTASteeringPlugin):
    """State-coupled Dynamic PASTA plugin implementing `ISteeringPlugin`."""

    plugin_name: str = "pasta_dynamic"
    plugin_version: str = "3.0.0"

    def __init__(
        self,
        target_spans: Sequence[str] = ("SPAN_DRIVES_AND_FINANCE", "SPAN_EXCHANGE_BOARD"),
        omega_stress_steepness: float = 2.2,
        alpha_min: float = 0.05,
        target_layers: Optional[Sequence[int]] = None,
        target_heads: Optional[Sequence[int]] = None,
        preserve_bos_sink: bool = False,
        execution_mode: str = "live_steer",
        **params: Any,
    ) -> None:
        super().__init__(
            target_spans=target_spans,
            alpha_downscale=1.0,
            target_layers=target_layers,
            target_heads=target_heads,
            preserve_bos_sink=preserve_bos_sink,
            execution_mode=execution_mode,
            **params,
        )
        self.omega_stress_steepness: float = max(0.0, float(omega_stress_steepness))
        self.alpha_min: float = max(1e-5, min(1.0, float(alpha_min)))

    def _resolve_alpha_per_row(
        self, batch_size: int, context: Dict[str, Any]
    ) -> List[float]:
        raw_stresses = context.get("agent_stress_list")
        if not raw_stresses:
            single_s = context.get("agent_stress", 0.0)
            stresses = [float(single_s)] * batch_size
        else:
            stresses = [
                float(raw_stresses[i]) if i < len(raw_stresses) else float(raw_stresses[-1])
                for i in range(batch_size)
            ]

        alphas: List[float] = []
        for s_val in stresses:
            s_clamped = max(0.0, min(1.0, s_val))
            a_val = max(
                self.alpha_min,
                min(1.0, math.exp(-self.omega_stress_steepness * s_clamped)),
            )
            alphas.append(a_val)
        return alphas

    def describe(self) -> Dict[str, Any]:
        info = super().describe()
        info.update(
            {
                "omega_stress_steepness": self.omega_stress_steepness,
                "alpha_min": self.alpha_min,
            }
        )
        return info
