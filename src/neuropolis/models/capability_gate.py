"""
Dual-Backend Capability Gate (`BackendCapabilityGate`).

Enforces hardware and mechanistic coupling invariants at startup:
  1. `BLACK_BOX` backends automatically force all white-box steering plugins to `[noop]`
     and record an explicit warning for `manifest.json`.
  2. `WHITE_BOX` backends detect GPU compute capability (`sm >= 8.0` -> `bfloat16` on
     RTX 3050 / A100 / H100; `sm_75` Turing -> `float16` on Kaggle Tesla T4; CPU -> `float32`).
  3. Attention backend auto-selection chooses fused `sdpa` for residual-only plugins
     (`repe`, `iti`) and strictly asserts `eager` whenever any attention-matrix plugin
     (`pasta`, `pasta_dynamic`, `additive_span`) or `shadow_attention_verification` is active.
"""

from __future__ import annotations

from typing import Literal, Optional, Sequence, Tuple
import torch

from neuropolis.core.contracts import (
    BackendType,
    CapabilityVerdict,
    ModelRuntimeConfig,
)
from neuropolis.core.protocols import ISteeringPlugin


def has_native_bf16(compute_capability: Optional[Tuple[int, int]]) -> bool:
    """Returns True strictly on Ampere+ GPUs (`sm >= 8.0`); False on Turing Tesla T4 (`sm_75`)."""
    return compute_capability is not None and compute_capability[0] >= 8


class BackendCapabilityGate:
    """Evaluates hardware capabilities against active steering plugins to emit `CapabilityVerdict`."""

    @staticmethod
    def detect_cuda_hardware() -> Tuple[bool, str, Optional[Tuple[int, int]]]:
        if not torch.cuda.is_available():
            return (False, "cpu", None)
        major, minor = torch.cuda.get_device_capability(0)
        name = str(torch.cuda.get_device_name(0))
        return (True, name, (int(major), int(minor)))

    @classmethod
    def evaluate(
        cls,
        model_cfg: ModelRuntimeConfig,
        steering_plugins: Sequence[ISteeringPlugin],
        *,
        shadow_attention_verification: bool = False,
        cuda_available: Optional[bool] = None,
        device_name: Optional[str] = None,
        compute_capability: Optional[Tuple[int, int]] = None,
    ) -> CapabilityVerdict:
        if cuda_available is None:
            det_cuda, det_name, det_cc = cls.detect_cuda_hardware()
        else:
            det_cuda = bool(cuda_available)
            det_name = device_name if device_name is not None else ("cuda:0" if det_cuda else "cpu")
            det_cc = compute_capability

        active_whitebox_plugins = [
            p.plugin_name
            for p in steering_plugins
            if p.requires_whitebox and p.execution_mode != "off"
        ]
        active_eager_plugins = [
            p.plugin_name
            for p in steering_plugins
            if p.requires_eager_attention and p.execution_mode != "off"
        ]

        # 1. BLACK_BOX Gate: disable white-box steering cleanly with explicit warning
        if model_cfg.backend_type == BackendType.BLACK_BOX:
            needs_override = bool(active_whitebox_plugins) or shadow_attention_verification
            warning: Optional[str] = None
            if needs_override:
                warning = (
                    "BLACK_BOX backend selected: white-box steering plugins "
                    f"{active_whitebox_plugins} (shadow_attn={shadow_attention_verification}) "
                    "are unsupported over HTTP APIs and have been forced to [noop]."
                )
            return CapabilityVerdict(
                backend_type=BackendType.BLACK_BOX,
                supports_whitebox_hooks=False,
                resolved_compute_dtype="float32",
                resolved_attn_impl="api_managed",
                steering_forced_noop=needs_override,
                device_name="http_api",
                cuda_compute_capability=None,
                warning_msg=warning,
            )

        # 2. WHITE_BOX Gate: resolve compute dtype strictly from hardware compute capability
        warnings_list: list[str] = []
        resolved_dtype: Literal["bfloat16", "float16", "float32"]
        if not det_cuda:
            resolved_dtype = "float32"
        elif model_cfg.compute_dtype == "auto":
            resolved_dtype = "bfloat16" if has_native_bf16(det_cc) else "float16"
        elif model_cfg.compute_dtype == "bfloat16" and not has_native_bf16(det_cc):
            resolved_dtype = "float16"
            warnings_list.append(
                f"Requested bfloat16 on non-Ampere GPU '{det_name}' (cc={det_cc}); "
                "safely resolved to float16."
            )
        else:
            resolved_dtype = model_cfg.compute_dtype

        # 3. WHITE_BOX Gate: resolve attention implementation (`sdpa` vs. `eager`)
        needs_eager = bool(active_eager_plugins) or shadow_attention_verification
        resolved_attn: Literal["sdpa", "eager"]
        if model_cfg.attn_implementation == "auto":
            resolved_attn = "eager" if needs_eager else "sdpa"
        elif model_cfg.attn_implementation == "sdpa" and needs_eager:
            resolved_attn = "eager"
            warnings_list.append(
                f"Overrode attn_implementation='sdpa' -> 'eager' because active attention "
                f"plugins {active_eager_plugins} or shadow_attention_verification={shadow_attention_verification} "
                "require explicit attention weights."
            )
        else:
            resolved_attn = model_cfg.attn_implementation

        return CapabilityVerdict(
            backend_type=BackendType.WHITE_BOX,
            supports_whitebox_hooks=True,
            resolved_compute_dtype=resolved_dtype,
            resolved_attn_impl=resolved_attn,
            steering_forced_noop=False,
            device_name=det_name,
            cuda_compute_capability=det_cc,
            warning_msg=" | ".join(warnings_list) if warnings_list else None,
        )
