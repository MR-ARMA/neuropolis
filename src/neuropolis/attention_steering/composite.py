"""
Ordered Multi-Plugin Steering Pipeline (`CompositeSteeringPipeline`).

Composes compatible `ISteeringPlugin` instances cleanly via `contextlib.ExitStack`,
automatically aggregating `requires_whitebox` and `requires_eager_attention` for
`BackendCapabilityGate` and merging per-agent `SteeringTelemetryPacket` outputs.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, ExitStack, contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence
import torch

from neuropolis.attention_steering.noop import NoOpSteeringPlugin
from neuropolis.core.contracts import SteeringTelemetryPacket
from neuropolis.core.protocols import ISteeringPlugin


class CompositeSteeringPipeline:
    """Priority-ordered composable wrapper implementing `ISteeringPlugin`."""

    plugin_name: str = "composite"
    plugin_version: str = "3.0.0"

    def __init__(self, plugins: Sequence[ISteeringPlugin]) -> None:
        self.plugins: List[ISteeringPlugin] = (
            list(plugins) if plugins else [NoOpSteeringPlugin()]
        )

    @property
    def requires_whitebox(self) -> bool:
        return any(
            p.requires_whitebox and p.execution_mode != "off" for p in self.plugins
        )

    @property
    def requires_eager_attention(self) -> bool:
        return any(
            p.requires_eager_attention and p.execution_mode != "off"
            for p in self.plugins
        )

    @property
    def execution_mode(self) -> str:
        modes = {p.execution_mode for p in self.plugins}
        if "live_steer" in modes:
            return "live_steer"
        if "mask_probe_only" in modes:
            return "mask_probe_only"
        return "off"

    @contextmanager
    def _enter_stage1(self, model: Any, context: Dict[str, Any]) -> Iterator[None]:
        with ExitStack() as stack:
            for plugin in self.plugins:
                if plugin.execution_mode != "off":
                    stack.enter_context(plugin.on_stage1_appraisal(model, context))
            yield

    def on_stage1_appraisal(
        self, model: Any, context: Dict[str, Any]
    ) -> AbstractContextManager[None]:
        return self._enter_stage1(model, context)

    def compute_gate_telemetry(
        self, batch_size: int, context: Dict[str, Any]
    ) -> List[SteeringTelemetryPacket]:
        bsz = max(0, int(batch_size))
        merged = [SteeringTelemetryPacket() for _ in range(bsz)]
        for plugin in self.plugins:
            packets = plugin.compute_gate_telemetry(bsz, context)
            for idx in range(min(bsz, len(packets))):
                pkt = packets[idx]
                merged[idx].active_plugins.extend(pkt.active_plugins)
                if pkt.probe_measurement is not None:
                    merged[idx].probe_measurement = pkt.probe_measurement
                if pkt.first_token_kl is not None:
                    merged[idx].first_token_kl = pkt.first_token_kl
                if pkt.shadow_span_attention_mass:
                    merged[idx].shadow_span_attention_mass.update(
                        pkt.shadow_span_attention_mass
                    )
                if pkt.plugin_diagnostics:
                    merged[idx].plugin_diagnostics.update(pkt.plugin_diagnostics)
        return merged

    @contextmanager
    def _enter_stage2(
        self,
        model: Any,
        gate_telemetry: Sequence[SteeringTelemetryPacket],
        context: Dict[str, Any],
    ) -> Iterator[None]:
        with ExitStack() as stack:
            for plugin in self.plugins:
                if plugin.execution_mode != "off":
                    stack.enter_context(
                        plugin.on_stage2_action(model, gate_telemetry, context)
                    )
            yield

    def on_stage2_action(
        self,
        model: Any,
        gate_telemetry: Sequence[SteeringTelemetryPacket],
        context: Dict[str, Any],
    ) -> AbstractContextManager[None]:
        return self._enter_stage2(model, gate_telemetry, context)

    def get_last_pooled_embeddings(self) -> Optional[torch.Tensor]:
        """Returns the first available Stage-1 pooled CoT embedding `[B, d_model]` for RL policies."""
        for plugin in self.plugins:
            getter = getattr(plugin, "get_last_pooled_embeddings", None)
            if callable(getter):
                emb = getter()
                if isinstance(emb, torch.Tensor):
                    return emb
        return None

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "execution_mode": self.execution_mode,
            "requires_whitebox": self.requires_whitebox,
            "requires_eager_attention": self.requires_eager_attention,
            "children": [p.describe() for p in self.plugins],
        }
