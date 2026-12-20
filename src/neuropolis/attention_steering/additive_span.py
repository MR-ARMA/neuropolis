"""
True Pre-Softmax 4D Additive Span Bias Plugin (`additive_span`).

Applies exact pre-softmax logit bias `b_j = alpha * 1[j in S_target]` directly inside
`self_attn`'s 4D causal attention mask (eliminating multiplicative `k_proj` hacks `R7`):
  - `apply_scope="prefill_only"`: biases prompt prefill (`Q > 1`) only.
  - `apply_scope="prefill_and_decode"`: biases prefill AND every autoregressive KV-cache
    decode step (`Q == 1`), preserving `+alpha` on prompt columns `[0, prompt_len)` and
    `0.0` on newly generated columns `[prompt_len, kv_len)`.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any, Dict, Iterator, List, Literal, Optional, Sequence, Tuple
import torch

from neuropolis.attention_steering.residual_pooler import (
    get_transformer_layers,
    resolve_effective_layer,
)
from neuropolis.core.contracts import SteeringTelemetryPacket
from neuropolis.core.registry import PluginNamespace, register_plugin


def infer_kv_seq_len(
    kwargs: Dict[str, Any],
    layer_idx: int,
    q_len: int,
    attention_mask: Optional[torch.Tensor],
) -> int:
    """Infers exact KV length across `transformers 4.44–4.5x+` prefill and cached decode calls."""
    if attention_mask is not None and attention_mask.dim() == 4:
        return int(attention_mask.size(-1))
    cache_pos = kwargs.get("cache_position")
    if isinstance(cache_pos, torch.Tensor) and cache_pos.numel() > 0:
        return int(cache_pos[-1].item()) + 1
    past_kv = kwargs.get("past_key_values", kwargs.get("past_key_value"))
    if past_kv is not None and hasattr(past_kv, "get_seq_length"):
        try:
            return int(past_kv.get_seq_length(layer_idx)) + q_len
        except TypeError:
            return int(past_kv.get_seq_length()) + q_len
    return q_len


def build_base_causal_mask_4d(
    batch_size: int,
    q_len: int,
    kv_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Constructs a standard `[B, 1, Q, K]` additive causal mask (`0.0` allowed, `min_dtype` masked)."""
    mask = torch.zeros((batch_size, 1, q_len, kv_len), device=device, dtype=dtype)
    if q_len > 1:
        min_val = torch.finfo(dtype).min
        offset = kv_len - q_len
        tri = torch.triu(
            torch.ones((q_len, kv_len), device=device, dtype=torch.bool),
            diagonal=offset + 1,
        )
        mask = mask.masked_fill(tri.view(1, 1, q_len, kv_len), min_val)
    return mask


def resolve_span_intervals(
    context: Dict[str, Any],
    target_spans: Sequence[str],
    batch_size: int,
) -> List[List[Tuple[int, int]]]:
    """Resolves per-batch-row `(start, end)` token spans from `context['span_maps']`."""
    raw_maps = context.get("span_maps")
    if not raw_maps:
        single_map = context.get("span_map")
        if isinstance(single_map, dict):
            raw_maps = [single_map] * batch_size
        else:
            return [[] for _ in range(batch_size)]

    per_row: List[List[Tuple[int, int]]] = []
    for row_i in range(batch_size):
        smap = raw_maps[row_i] if row_i < len(raw_maps) else raw_maps[-1]
        intervals: List[Tuple[int, int]] = []
        if isinstance(smap, dict):
            for name in target_spans:
                span = smap.get(name)
                if span is not None and len(span) == 2:
                    intervals.append((int(span[0]), int(span[1])))
        per_row.append(intervals)
    return per_row


@register_plugin(PluginNamespace.ATTENTION_STEERING, "additive_span")
class AdditiveSpanBiasPlugin:
    """Pre-softmax 4D additive logit bias plugin supporting prefill-only & prefill+decode."""

    plugin_name: str = "additive_span"
    plugin_version: str = "3.0.0"
    requires_whitebox: bool = True
    requires_eager_attention: bool = True

    def __init__(
        self,
        target_spans: Sequence[str] = ("SPAN_DRIVES_AND_FINANCE", "SPAN_EXCHANGE_BOARD"),
        alpha_bias: float = 2.0,
        target_layers: Optional[Sequence[int]] = None,
        apply_scope: Literal["prefill_only", "prefill_and_decode"] = "prefill_and_decode",
        execution_mode: str = "live_steer",
        **params: Any,
    ) -> None:
        self.target_spans: List[str] = list(target_spans)
        self.alpha_bias: float = float(alpha_bias)
        self.target_layers: Optional[List[int]] = (
            [int(x) for x in target_layers] if target_layers is not None else None
        )
        self.apply_scope: Literal["prefill_only", "prefill_and_decode"] = apply_scope
        self.execution_mode: str = str(execution_mode)
        self.extra_params: Dict[str, Any] = dict(params)
        self._last_steps_hooked: int = 0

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
                        "alpha_bias": self.alpha_bias,
                        "apply_scope": self.apply_scope,
                        "execution_mode": self.execution_mode,
                    }
                },
            )
            for _ in range(max(0, int(batch_size)))
        ]

    @contextmanager
    def _attach_bias_hooks(
        self, model: Any, context: Dict[str, Any]
    ) -> Iterator[None]:
        self._last_steps_hooked = 0
        if (
            model is None
            or self.execution_mode != "live_steer"
            or abs(self.alpha_bias) <= 1e-12
        ):
            yield
            return

        layers = get_transformer_layers(model)
        if layers is None:
            yield
            return

        num_layers = len(layers)
        if self.target_layers is None:
            layer_list = list(range(num_layers))
        else:
            layer_list = sorted(
                {resolve_effective_layer(l_i, num_layers) for l_i in self.target_layers}
            )

        handles: List[Any] = []

        def _make_pre_hook(l_idx: int) -> Any:
            def _pre_hook(
                mod: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
            ) -> Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]]:
                hidden = kwargs.get("hidden_states", args[0] if args else None)
                if not isinstance(hidden, torch.Tensor) or hidden.dim() != 3:
                    return None
                bsz, q_len, _ = hidden.shape
                if self.apply_scope == "prefill_only" and q_len == 1:
                    return None

                attn_mask = kwargs.get("attention_mask")
                kv_len = infer_kv_seq_len(kwargs, l_idx, q_len, attn_mask)
                intervals_per_row = resolve_span_intervals(
                    context, self.target_spans, bsz
                )
                if not any(intervals_per_row):
                    return None

                if attn_mask is None:
                    base_mask = build_base_causal_mask_4d(
                        bsz, q_len, kv_len, hidden.device, hidden.dtype
                    )
                else:
                    base_mask = attn_mask

                bias = torch.zeros(
                    (bsz, 1, 1, kv_len), device=hidden.device, dtype=base_mask.dtype
                )
                for row_i, row_spans in enumerate(intervals_per_row):
                    for s_lo, s_hi in row_spans:
                        lo = max(0, min(kv_len, s_lo))
                        hi = max(lo, min(kv_len, s_hi))
                        if hi > lo:
                            bias[row_i, 0, 0, lo:hi] = self.alpha_bias

                self._last_steps_hooked += 1
                new_kwargs = dict(kwargs)
                new_kwargs["attention_mask"] = base_mask + bias
                return (args, new_kwargs)

            return _pre_hook

        for l_i in layer_list:
            self_attn = getattr(layers[l_i], "self_attn", None)
            if self_attn is not None:
                handles.append(
                    self_attn.register_forward_pre_hook(
                        _make_pre_hook(l_i), with_kwargs=True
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
        return self._attach_bias_hooks(model, context)

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "execution_mode": self.execution_mode,
            "alpha_bias": self.alpha_bias,
            "apply_scope": self.apply_scope,
            "target_spans": self.target_spans,
        }
