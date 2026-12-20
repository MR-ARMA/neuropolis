"""
PASTA — Post-hoc Attention Steering (Zhang et al., 2023 [VERIFY]) Plugin (`pasta`).

Implements exact head-specific PASTA renormalization across selected heads `(l, h)`:
    A_pasta[t, s] = (m[t, s] * A[t, s]) / sum_k (m[t, k] * A[t, k])
    where m[t, s] = 1 if s in S_focus else alpha_downscale in (0, 1].

Uses the exact pre-softmax mathematical identity `z'[t, s] = z[t, s] + ln(m[t, s])`,
guaranteeing machine-precision parity (`< 1e-5`) with manual post-softmax renormalization
while remaining 100% compatible with HF Qwen2/Llama/Mistral KV-cache decode.

Dual Execution Modes:
  - `execution_mode="live_steer"`: actively steers attention on target heads/layers.
  - `execution_mode="mask_probe_only"`: ZERO live logit mutation (bit-identical to `NoOp`),
    while computing and logging the exact counterfactual PASTA attention-mass shift for
    experimental inspection.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager, nullcontext
import math
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
import torch

from neuropolis.attention_steering.additive_span import (
    build_base_causal_mask_4d,
    infer_kv_seq_len,
    resolve_span_intervals,
)
from neuropolis.attention_steering.residual_pooler import (
    get_transformer_layers,
    resolve_effective_layer,
)
from neuropolis.core.contracts import SteeringTelemetryPacket
from neuropolis.core.registry import PluginNamespace, register_plugin


def compute_manual_pasta_renormalization(
    attn_probs: torch.Tensor,
    focus_mask_1d: torch.Tensor,
    alpha_downscale: float,
    head_indices: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """
    Reference post-softmax PASTA formula `(m * A) / sum(m * A)` on `[B, H, Q, K]`.
    Used both by `mask_probe_only` telemetry and Probe `P2` exact parity verification.
    """
    probs = attn_probs.detach().float().clone()
    alpha = max(1e-6, min(1.0, float(alpha_downscale)))
    # m_vec: 1.0 on focus keys, alpha on non-focus keys
    m_vec = torch.where(
        focus_mask_1d.to(probs.device),
        torch.ones_like(focus_mask_1d, dtype=torch.float32, device=probs.device),
        torch.full_like(focus_mask_1d, alpha, dtype=torch.float32, device=probs.device),
    )
    num_heads = int(probs.size(1))
    selected = (
        [h for h in head_indices if 0 <= h < num_heads]
        if head_indices is not None
        else list(range(num_heads))
    )
    for h_idx in selected:
        weighted = probs[:, h_idx, :, :] * m_vec[:, None, :]
        denom = weighted.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        probs[:, h_idx, :, :] = weighted / denom
    return probs


@register_plugin(PluginNamespace.ATTENTION_STEERING, "pasta")
class PASTASteeringPlugin:
    """Drop-in PASTA attention steering & read-only mask probe plugin (`ISteeringPlugin`)."""

    plugin_name: str = "pasta"
    plugin_version: str = "3.0.0"
    requires_whitebox: bool = True
    requires_eager_attention: bool = True

    def __init__(
        self,
        target_spans: Sequence[str] = ("SPAN_DRIVES_AND_FINANCE", "SPAN_EXCHANGE_BOARD"),
        alpha_downscale: float = 0.15,
        target_layers: Optional[Sequence[int]] = None,
        target_heads: Optional[Sequence[int]] = None,
        preserve_bos_sink: bool = False,
        execution_mode: str = "live_steer",
        **params: Any,
    ) -> None:
        self.target_spans: List[str] = list(target_spans)
        self.alpha_downscale: float = max(1e-5, min(1.0, float(alpha_downscale)))
        self.target_layers: Optional[List[int]] = (
            [int(x) for x in target_layers] if target_layers is not None else None
        )
        self.target_heads: Optional[List[int]] = (
            [int(x) for x in target_heads] if target_heads is not None else None
        )
        self.preserve_bos_sink: bool = bool(preserve_bos_sink)
        self.execution_mode: str = str(execution_mode)
        self.extra_params: Dict[str, Any] = dict(params)
        self._probe_diagnostics: Dict[str, float] = {}

    def _resolve_alpha_per_row(
        self, batch_size: int, context: Dict[str, Any]
    ) -> List[float]:
        """Hook overridden by `DynamicPASTASteeringPlugin` for stress-coupled downscaling."""
        return [self.alpha_downscale] * batch_size

    def _resolve_target_layers(self, num_layers: int) -> List[int]:
        if self.target_layers is None:
            return list(range(num_layers))
        return sorted(
            {resolve_effective_layer(l_i, num_layers) for l_i in self.target_layers}
        )

    def _resolve_num_heads(self, model: Any, self_attn: Any) -> int:
        for attr in ("num_heads", "num_attention_heads"):
            val = getattr(self_attn, attr, None)
            if isinstance(val, int) and val > 0:
                return val
        cfg = getattr(model, "config", None)
        return int(getattr(cfg, "num_attention_heads", 1))

    def on_stage1_appraisal(
        self, model: Any, context: Dict[str, Any]
    ) -> AbstractContextManager[None]:
        return nullcontext()

    def compute_gate_telemetry(
        self, batch_size: int, context: Dict[str, Any]
    ) -> List[SteeringTelemetryPacket]:
        bsz = max(0, int(batch_size))
        alphas = self._resolve_alpha_per_row(bsz, context)
        packets: List[SteeringTelemetryPacket] = []
        for idx in range(bsz):
            diag: Dict[str, Any] = {
                "execution_mode": self.execution_mode,
                "alpha_downscale": round(float(alphas[idx]), 6),
                "target_spans": list(self.target_spans),
            }
            if self._probe_diagnostics:
                diag.update(self._probe_diagnostics)
            packets.append(
                SteeringTelemetryPacket(
                    active_plugins=[self.plugin_name],
                    plugin_diagnostics={self.plugin_name: diag},
                )
            )
        return packets

    @contextmanager
    def _attach_pasta_hooks(
        self, model: Any, context: Dict[str, Any]
    ) -> Iterator[None]:
        self._probe_diagnostics = {}
        if model is None or self.execution_mode == "off":
            yield
            return

        layers = get_transformer_layers(model)
        if layers is None:
            yield
            return

        layer_list = self._resolve_target_layers(len(layers))
        handles: List[Any] = []

        if self.execution_mode == "mask_probe_only":
            # Read-only counterfactual mask inspection: ZERO mutation to live forward pass!
            unsteered_masses: List[float] = []
            counterfactual_masses: List[float] = []

            def _make_probe_hook() -> Any:
                def _post_hook(mod: Any, inp: Any, out: Any) -> None:
                    if not isinstance(out, tuple) or len(out) < 2:
                        return
                    attn_w = out[1]
                    if not isinstance(attn_w, torch.Tensor) or attn_w.dim() != 4:
                        return
                    bsz, num_heads, _, kv_len = attn_w.shape
                    intervals_per_row = resolve_span_intervals(
                        context, self.target_spans, bsz
                    )
                    if not any(intervals_per_row):
                        return
                    focus_mask = torch.zeros((bsz, kv_len), dtype=torch.bool)
                    for row_i, spans in enumerate(intervals_per_row):
                        for s_lo, s_hi in spans:
                            lo = max(0, min(kv_len, s_lo))
                            hi = max(lo, min(kv_len, s_hi))
                            if hi > lo:
                                focus_mask[row_i, lo:hi] = True
                    alphas = self._resolve_alpha_per_row(bsz, context)
                    sel_heads = (
                        [h for h in self.target_heads if 0 <= h < num_heads]
                        if self.target_heads is not None
                        else list(range(num_heads))
                    )
                    cf_probs = compute_manual_pasta_renormalization(
                        attn_w, focus_mask, alphas[0], head_indices=sel_heads
                    )
                    f_mask_dev = focus_mask.to(attn_w.device)
                    base_mass = float(
                        attn_w.detach().float()[:, sel_heads, -1, :]
                        .mean(dim=1)
                        .masked_select(f_mask_dev)
                        .sum()
                        .item()
                    ) / float(max(1, bsz))
                    cf_mass = float(
                        cf_probs[:, sel_heads, -1, :]
                        .mean(dim=1)
                        .masked_select(focus_mask.to(cf_probs.device))
                        .sum()
                        .item()
                    ) / float(max(1, bsz))
                    unsteered_masses.append(base_mass)
                    counterfactual_masses.append(cf_mass)

                return _post_hook

            for l_i in layer_list:
                self_attn = getattr(layers[l_i], "self_attn", None)
                if self_attn is not None:
                    handles.append(self_attn.register_forward_hook(_make_probe_hook()))
            try:
                yield
            finally:
                for handle in handles:
                    handle.remove()
                if unsteered_masses:
                    u_m = sum(unsteered_masses) / len(unsteered_masses)
                    c_m = sum(counterfactual_masses) / len(counterfactual_masses)
                    self._probe_diagnostics = {
                        "probe_unsteered_span_mass": round(u_m, 6),
                        "probe_counterfactual_pasta_span_mass": round(c_m, 6),
                        "probe_counterfactual_delta_mass": round(c_m - u_m, 6),
                    }
            return

        # LIVE STEER MODE: exact pre-softmax ln(alpha) head-specific mask injection
        def _make_live_pre_hook(l_idx: int, num_heads: int) -> Any:
            sel_heads = (
                [h for h in self.target_heads if 0 <= h < num_heads]
                if self.target_heads is not None
                else list(range(num_heads))
            )

            def _pre_hook(
                mod: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
            ) -> Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]]:
                hidden = kwargs.get("hidden_states", args[0] if args else None)
                if not isinstance(hidden, torch.Tensor) or hidden.dim() != 3:
                    return None
                bsz, q_len, _ = hidden.shape
                alphas = self._resolve_alpha_per_row(bsz, context)
                if all(abs(a - 1.0) <= 1e-8 for a in alphas) or not sel_heads:
                    return None

                intervals_per_row = resolve_span_intervals(
                    context, self.target_spans, bsz
                )
                if not any(intervals_per_row):
                    return None

                attn_mask = kwargs.get("attention_mask")
                kv_len = infer_kv_seq_len(kwargs, l_idx, q_len, attn_mask)
                if attn_mask is None:
                    base_mask = build_base_causal_mask_4d(
                        bsz, q_len, kv_len, hidden.device, hidden.dtype
                    )
                else:
                    base_mask = attn_mask

                # Build head-specific log-downscale tensor `[B, num_heads, 1, kv_len]`
                log_bias = torch.zeros(
                    (bsz, num_heads, 1, kv_len),
                    device=hidden.device,
                    dtype=base_mask.dtype,
                )
                for row_i, row_spans in enumerate(intervals_per_row):
                    if not row_spans:
                        continue
                    alpha_i = max(1e-6, min(1.0, float(alphas[row_i])))
                    if abs(alpha_i - 1.0) <= 1e-8:
                        continue
                    log_alpha = math.log(alpha_i)
                    row_vec = torch.full(
                        (kv_len,),
                        log_alpha,
                        device=hidden.device,
                        dtype=base_mask.dtype,
                    )
                    if self.preserve_bos_sink and kv_len > 0:
                        row_vec[0] = 0.0
                    for s_lo, s_hi in row_spans:
                        lo = max(0, min(kv_len, s_lo))
                        hi = max(lo, min(kv_len, s_hi))
                        if hi > lo:
                            row_vec[lo:hi] = 0.0
                    for h_idx in sel_heads:
                        log_bias[row_i, h_idx, 0, :] = row_vec

                new_kwargs = dict(kwargs)
                new_kwargs["attention_mask"] = base_mask + log_bias
                return (args, new_kwargs)

            return _pre_hook

        for l_i in layer_list:
            self_attn = getattr(layers[l_i], "self_attn", None)
            if self_attn is not None:
                n_heads = self._resolve_num_heads(model, self_attn)
                handles.append(
                    self_attn.register_forward_pre_hook(
                        _make_live_pre_hook(l_i, n_heads), with_kwargs=True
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
        if self.execution_mode == "off":
            return nullcontext()
        return self._attach_pasta_hooks(model, context)

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "execution_mode": self.execution_mode,
            "alpha_downscale": self.alpha_downscale,
            "target_spans": self.target_spans,
            "target_layers": self.target_layers,
            "target_heads": self.target_heads,
        }
