"""
Single Shared Stage-1 Residual Stream Pooler (`Stage1ResidualPooler`).

Permanently closes `BUG-02` by guaranteeing token-for-token identical residual pooling
between `scripts/extract_repe_vectors.py`, `attention_steering/repe.py`, and
`attention_steering/controls.py`.

Accumulates vectors strictly on GPU during generation and performs exactly ONE
GPU->CPU transfer (`[B, d_model]`) per layer upon context exit (zero per-token CUDA syncs).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Literal, Optional, Sequence
import torch


def resolve_effective_layer(target_layer: int, num_layers: int) -> int:
    """Clamps/maps target layer cleanly for both full models and tiny CI test models."""
    if 0 <= int(target_layer) < int(num_layers):
        return int(target_layer)
    return max(0, int(num_layers) // 2)


def get_transformer_layers(model: Any) -> Optional[Sequence[Any]]:
    """Extracts the sequential decoder block list from standard Qwen2/Llama/Mistral HF models."""
    base = getattr(model, "model", model)
    layers = getattr(base, "layers", None)
    if layers is not None:
        return layers  # type: ignore[no-any-return]
    return None


@dataclass
class PooledLayerResiduals:
    """CPU float32 pooled residual representations for one transformer layer."""

    layer_idx: int
    pooled_cpu: torch.Tensor
    tokens_inspected: int


class Stage1ResidualPooler:
    """
    Shared residual capture engine across extraction and live inference.
    Default `include_prefill_last=False` pools strictly over generated CoT decode tokens
    `1..appraisal_window_tokens` (falling back to `prefill_last` only if 0 decode steps ran).
    """

    def __init__(
        self,
        pooling_mode: Literal[
            "early_appraisal_cot", "mean_cot", "last_cot_token"
        ] = "early_appraisal_cot",
        appraisal_window_tokens: int = 20,
        include_prefill_last: bool = False,
    ) -> None:
        self.pooling_mode = pooling_mode
        self.appraisal_window_tokens = max(1, int(appraisal_window_tokens))
        self.include_prefill_last = bool(include_prefill_last)
        self.results: Dict[int, PooledLayerResiduals] = {}

    @contextmanager
    def capture_layers(
        self, model: Any, layer_indices: Sequence[int]
    ) -> Iterator[Dict[int, PooledLayerResiduals]]:
        self.results = {}
        layers = get_transformer_layers(model)
        if model is None or layers is None or not layer_indices:
            yield self.results
            return

        num_layers = len(layers)
        resolved_layers = sorted(
            {resolve_effective_layer(l_i, num_layers) for l_i in layer_indices}
        )

        state: Dict[int, Dict[str, Any]] = {
            l_i: {
                "prefill_done": False,
                "prefill_last_gpu": None,
                "sum_gpu": None,
                "last_gpu": None,
                "decode_steps": 0,
                "accum_count": 0,
            }
            for l_i in resolved_layers
        }
        handles: List[Any] = []

        def _make_hook(l_idx: int) -> Any:
            st = state[l_idx]

            def _hook(mod: Any, inp: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                if not isinstance(h, torch.Tensor) or h.dim() != 3:
                    return
                seq_len = int(h.size(1))
                vec = h[:, -1, :].detach().float()

                if seq_len > 1 and not st["prefill_done"]:
                    st["prefill_done"] = True
                    st["prefill_last_gpu"] = vec
                    if self.include_prefill_last and self.pooling_mode in (
                        "early_appraisal_cot",
                        "mean_cot",
                    ):
                        st["sum_gpu"] = vec.clone()
                        st["accum_count"] = 1
                else:
                    st["decode_steps"] += 1
                    st["last_gpu"] = vec
                    if self.pooling_mode == "early_appraisal_cot":
                        if st["decode_steps"] <= self.appraisal_window_tokens:
                            if st["sum_gpu"] is None:
                                st["sum_gpu"] = vec.clone()
                            else:
                                st["sum_gpu"].add_(vec)
                            st["accum_count"] += 1
                    elif self.pooling_mode == "mean_cot":
                        if st["sum_gpu"] is None:
                            st["sum_gpu"] = vec.clone()
                        else:
                            st["sum_gpu"].add_(vec)
                        st["accum_count"] += 1

            return _hook

        for l_i in resolved_layers:
            handles.append(layers[l_i].register_forward_hook(_make_hook(l_i)))

        try:
            yield self.results
        finally:
            for handle in handles:
                handle.remove()

            for l_i in resolved_layers:
                st = state[l_i]
                pooled_gpu: Optional[torch.Tensor] = None
                cnt = 0
                if self.pooling_mode == "last_cot_token" and st["last_gpu"] is not None:
                    pooled_gpu = st["last_gpu"]
                    cnt = 1
                elif st["sum_gpu"] is not None and st["accum_count"] > 0:
                    pooled_gpu = st["sum_gpu"] / float(st["accum_count"])
                    cnt = int(st["accum_count"])
                elif st["prefill_last_gpu"] is not None:
                    pooled_gpu = st["prefill_last_gpu"]
                    cnt = 1

                if pooled_gpu is not None:
                    self.results[l_i] = PooledLayerResiduals(
                        layer_idx=l_i,
                        pooled_cpu=pooled_gpu.to("cpu", dtype=torch.float32),
                        tokens_inspected=cnt,
                    )
