"""
Inference-Time Intervention — ITI (Li et al., 2023 [VERIFY]) Plugin (`iti`).

Shifts calibrated attention-head outputs immediately prior to `self_attn.o_proj`:
    h_t^(l, h) <-- h_t^(l, h) + alpha_iti * sigma^(l, h) * theta_hat^(l, h)

Because ITI hooks `o_proj` input tensors rather than attention probability matrices,
`requires_eager_attention` is `False` (runs at full fused `sdpa` speed).
"""

from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager, nullcontext
import os
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
import torch
import torch.nn.functional as F

from neuropolis.attention_steering.residual_pooler import (
    get_transformer_layers,
    resolve_effective_layer,
)
from neuropolis.core.contracts import SteeringTelemetryPacket
from neuropolis.core.registry import PluginNamespace, register_plugin


@register_plugin(PluginNamespace.ATTENTION_STEERING, "iti")
class ITISteeringPlugin:
    """Head-level Inference-Time Intervention plugin implementing `ISteeringPlugin`."""

    plugin_name: str = "iti"
    plugin_version: str = "3.0.0"
    requires_whitebox: bool = True
    requires_eager_attention: bool = False

    def __init__(
        self,
        alpha_iti: float = 2.0,
        artifact_path: Optional[str] = None,
        head_directions: Optional[Dict[Tuple[int, int], Tuple[torch.Tensor, float]]] = None,
        execution_mode: str = "live_steer",
        **params: Any,
    ) -> None:
        self.alpha_iti: float = float(alpha_iti)
        self.artifact_path: Optional[str] = artifact_path
        self.execution_mode: str = str(execution_mode)
        self.extra_params: Dict[str, Any] = dict(params)
        self._head_directions: Dict[Tuple[int, int], Tuple[torch.Tensor, float]] = {}
        self._device_cache: Dict[Tuple[int, str, str], torch.Tensor] = {}

        if head_directions is not None:
            self.attach_head_directions(head_directions)
        elif artifact_path is not None and os.path.exists(artifact_path):
            self.load_from_pt(artifact_path)

    def attach_head_directions(
        self, head_directions: Dict[Tuple[int, int], Tuple[torch.Tensor, float]]
    ) -> None:
        self._head_directions = {}
        for (l_i, h_i), (vec, sigma) in head_directions.items():
            unit_vec = F.normalize(vec.detach().float().cpu(), p=2, dim=0, eps=1e-6)
            self._head_directions[(int(l_i), int(h_i))] = (unit_vec, float(sigma))
        self._device_cache.clear()

    def load_from_pt(self, path: str) -> None:
        if not os.path.exists(path):
            raise FileNotFoundError(f"ITI head-direction artifact not found at '{path}'.")
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(saved, dict) or "head_directions" not in saved:
            raise ValueError(f"Invalid ITI artifact payload at '{path}'.")
        self.attach_head_directions(saved["head_directions"])

    def on_stage1_appraisal(
        self, model: Any, context: Dict[str, Any]
    ) -> AbstractContextManager[None]:
        return nullcontext()

    def compute_gate_telemetry(
        self, batch_size: int, context: Dict[str, Any]
    ) -> List[SteeringTelemetryPacket]:
        return [
            SteeringTelemetryPacket(
                active_plugins=[self.plugin_name],
                plugin_diagnostics={
                    self.plugin_name: {
                        "alpha_iti": self.alpha_iti,
                        "num_active_heads": len(self._head_directions),
                        "execution_mode": self.execution_mode,
                    }
                },
            )
            for _ in range(max(0, int(batch_size)))
        ]

    @contextmanager
    def _attach_iti_hooks(self, model: Any) -> Iterator[None]:
        if (
            model is None
            or self.execution_mode != "live_steer"
            or abs(self.alpha_iti) <= 1e-12
            or not self._head_directions
        ):
            yield
            return

        layers = get_transformer_layers(model)
        if layers is None:
            yield
            return

        num_layers = len(layers)
        num_heads = int(getattr(getattr(model, "config", None), "num_attention_heads", 1))
        hidden_size = int(getattr(getattr(model, "config", None), "hidden_size", 1))
        head_dim = hidden_size // max(1, num_heads)

        # Group head interventions by resolved layer index
        by_layer: Dict[int, List[Tuple[int, torch.Tensor, float]]] = {}
        for (l_i, h_i), (u_vec, sigma) in self._head_directions.items():
            eff_l = resolve_effective_layer(l_i, num_layers)
            if 0 <= h_i < num_heads and u_vec.numel() == head_dim:
                by_layer.setdefault(eff_l, []).append((h_i, u_vec, sigma))

        handles: List[Any] = []

        def _make_o_proj_pre_hook(
            l_idx: int, head_specs: List[Tuple[int, torch.Tensor, float]]
        ) -> Any:
            def _pre_hook(
                mod: Any, inp: Tuple[Any, ...]
            ) -> Optional[Tuple[Any, ...]]:
                if not inp or not isinstance(inp[0], torch.Tensor):
                    return None
                x = inp[0]
                if x.dim() != 3 or x.size(-1) != num_heads * head_dim:
                    return None

                cache_key = (l_idx, str(x.device), str(x.dtype))
                delta_flat = self._device_cache.get(cache_key)
                if delta_flat is None:
                    delta_heads = torch.zeros(
                        (num_heads, head_dim), device=x.device, dtype=torch.float32
                    )
                    for h_idx, u_vec, sigma in head_specs:
                        delta_heads[h_idx] += sigma * u_vec.to(x.device)
                    delta_flat = delta_heads.reshape(1, 1, num_heads * head_dim).to(x.dtype)
                    self._device_cache[cache_key] = delta_flat

                scaled_delta = float(self.alpha_iti) * delta_flat
                if x.size(1) == 1:
                    x_mod = x + scaled_delta
                else:
                    x_mod = x.clone()
                    x_mod[:, -1:, :] = x_mod[:, -1:, :] + scaled_delta
                return (x_mod,) + inp[1:]

            return _pre_hook

        for l_idx, head_specs in by_layer.items():
            self_attn = getattr(layers[l_idx], "self_attn", None)
            o_proj = getattr(self_attn, "o_proj", None) if self_attn is not None else None
            if o_proj is not None:
                handles.append(
                    o_proj.register_forward_pre_hook(
                        _make_o_proj_pre_hook(l_idx, head_specs)
                    )
                )

        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    def on_stage2_action(
        self,
        model: Any,
        gate_telemetry: Sequence[SteeringTelemetryPacket],
        context: Dict[str, Any],
    ) -> AbstractContextManager[None]:
        return self._attach_iti_hooks(model)

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "execution_mode": self.execution_mode,
            "alpha_iti": self.alpha_iti,
            "num_active_heads": len(self._head_directions),
        }
