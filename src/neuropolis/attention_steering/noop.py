"""Strict zero-overhead identity steering plugin (`OFF` state)."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Any, Dict, List, Sequence

from neuropolis.core.contracts import SteeringTelemetryPacket
from neuropolis.core.registry import PluginNamespace, register_plugin


@register_plugin(PluginNamespace.ATTENTION_STEERING, "noop")
class NoOpSteeringPlugin:
    """Identity steering plugin attaching zero hooks and leaving logits bit-identical."""

    plugin_name: str = "noop"
    plugin_version: str = "3.0.0"
    requires_whitebox: bool = False
    requires_eager_attention: bool = False
    execution_mode: str = "off"

    def __init__(self, **params: Any) -> None:
        self.params: Dict[str, Any] = dict(params)
        self.execution_mode = "off"

    def on_stage1_appraisal(
        self, model: Any, context: Dict[str, Any]
    ) -> AbstractContextManager[None]:
        return nullcontext()

    def compute_gate_telemetry(
        self, batch_size: int, context: Dict[str, Any]
    ) -> List[SteeringTelemetryPacket]:
        return [
            SteeringTelemetryPacket(active_plugins=[self.plugin_name])
            for _ in range(max(0, int(batch_size)))
        ]

    def on_stage2_action(
        self,
        model: Any,
        gate_telemetry: Sequence[SteeringTelemetryPacket],
        context: Dict[str, Any],
    ) -> AbstractContextManager[None]:
        return nullcontext()

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "execution_mode": self.execution_mode,
        }
