"""
Dynamic PASTA — Stress- or Endogenous-Lambda- or Outer-RL-Gated Attention Steering (`pasta_dynamic`).

Supports three pluggable gating sources (`gate_source`):
  - `"stress"` (v3.1 default): `alpha(S) = clip(exp(-omega * S), alpha_min, 1.0)`.
  - `"endogenous_lambda"` (v3.2.1): `alpha(lambda_t) = clip(exp(-omega * lambda_t), alpha_min, 1.0)`
    reading endogenous `lambda_t` from `context["endogenous_lambdas"]` OR directly from
    `gate_telemetry[i].probe_measurement.endogenous_lambda` (eliminating silent zero-fallback).
  - `"outer_alpha"` (v3.2.1 Outer RL): reads exact `alpha_pasta` directly from
    `context["outer_interventions"]`.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
import math
from typing import Any, Dict, List, Literal, Optional, Sequence

from neuropolis.attention_steering.pasta import PASTASteeringPlugin
from neuropolis.core.contracts import OuterIntervention, SteeringTelemetryPacket
from neuropolis.core.registry import PluginNamespace, register_plugin


@register_plugin(PluginNamespace.ATTENTION_STEERING, "pasta_dynamic")
class DynamicPASTASteeringPlugin(PASTASteeringPlugin):
    """State-, lambda-, or outer-RL-coupled Dynamic PASTA plugin (`ISteeringPlugin`)."""

    plugin_name: str = "pasta_dynamic"
    plugin_version: str = "3.2.1"

    def __init__(
        self,
        target_spans: Sequence[str] = ("SPAN_EXCHANGE_BOARD", "SPAN_RECALLED_LOGS"),
        omega_stress_steepness: float = 1.0,
        alpha_min: float = 0.30,
        gate_source: Literal["stress", "endogenous_lambda", "outer_alpha"] = "stress",
        target_layers: Optional[Sequence[int]] = None,
        target_heads: Optional[Sequence[int]] = None,
        preserve_bos_sink: bool = True,
        restrict_to_scope_span: bool = True,
        require_eager_for_live_steer: bool = True,
        execution_mode: str = "live_steer",
        **params: Any,
    ) -> None:
        super().__init__(
            target_spans=target_spans,
            alpha_downscale=1.0,
            target_layers=target_layers,
            target_heads=target_heads,
            preserve_bos_sink=preserve_bos_sink,
            restrict_to_scope_span=restrict_to_scope_span,
            require_eager_for_live_steer=require_eager_for_live_steer,
            execution_mode=execution_mode,
            **params,
        )
        self.omega_stress_steepness: float = max(0.0, float(omega_stress_steepness))
        self.alpha_min: float = max(1e-5, min(1.0, float(alpha_min)))
        self.gate_source: Literal["stress", "endogenous_lambda", "outer_alpha"] = gate_source

    def _resolve_alpha_per_row(
        self, batch_size: int, context: Dict[str, Any]
    ) -> List[float]:
        if self.gate_source == "outer_alpha":
            outer_list: Optional[Sequence[OuterIntervention]] = context.get(
                "outer_interventions"
            )
            if outer_list:
                return [
                    max(
                        self.alpha_min,
                        min(
                            1.0,
                            float(
                                outer_list[i].alpha_pasta
                                if i < len(outer_list)
                                else outer_list[-1].alpha_pasta
                            ),
                        ),
                    )
                    for i in range(batch_size)
                ]
            return [1.0] * batch_size

        if self.gate_source == "endogenous_lambda":
            raw_lams = context.get("endogenous_lambdas")
            if raw_lams:
                signals = [
                    float(raw_lams[i]) if i < len(raw_lams) else float(raw_lams[-1])
                    for i in range(batch_size)
                ]
            else:
                signals = [0.0] * batch_size
        else:
            raw_stresses = context.get("agent_stress_list")
            if not raw_stresses:
                single_s = context.get("agent_stress", 0.0)
                signals = [float(single_s)] * batch_size
            else:
                signals = [
                    float(raw_stresses[i])
                    if i < len(raw_stresses)
                    else float(raw_stresses[-1])
                    for i in range(batch_size)
                ]

        alphas: List[float] = []
        for s_val in signals:
            s_clamped = max(0.0, min(1.0, s_val))
            a_val = max(
                self.alpha_min,
                min(1.0, math.exp(-self.omega_stress_steepness * s_clamped)),
            )
            alphas.append(a_val)
        return alphas

    def on_stage2_action(
        self,
        model: Any,
        gate_telemetry: Sequence[SteeringTelemetryPacket],
        context: Dict[str, Any],
    ) -> AbstractContextManager[None]:
        if self.execution_mode == "off":
            return nullcontext()
        eff_ctx = context
        if (
            self.gate_source == "endogenous_lambda"
            and not context.get("endogenous_lambdas")
            and gate_telemetry
        ):
            lams = [
                float(pkt.probe_measurement.endogenous_lambda)
                if pkt.probe_measurement is not None
                else 0.0
                for pkt in gate_telemetry
            ]
            eff_ctx = dict(context)
            eff_ctx["endogenous_lambdas"] = lams
        return self._attach_pasta_hooks(model, eff_ctx)

    def describe(self) -> Dict[str, Any]:
        info = super().describe()
        info.update(
            {
                "gate_source": self.gate_source,
                "omega_stress_steepness": self.omega_stress_steepness,
                "alpha_min": self.alpha_min,
            }
        )
        return info
