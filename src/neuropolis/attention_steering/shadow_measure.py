"""
Genuine Eager Shadow Attention & First-Token KL Divergence Verifier (`ShadowAttentionMeasurer`).

Eliminates surrogate attention approximations (`R7`): computes span attention mass strictly
from true `output_attentions=True` softmax probability tensors `[B, H, Q, K]`.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn.functional as F


class ShadowAttentionMeasurer:
    """Computes exact attention span mass and first-token KL divergence."""

    @staticmethod
    def compute_span_attention_mass(
        attentions: Sequence[torch.Tensor],
        span_map: Dict[str, Tuple[int, int]],
        *,
        batch_index: int = 0,
        query_pos: int = -1,
        layer_indices: Optional[Sequence[int]] = None,
    ) -> Dict[str, float]:
        """
        Aggregates exact softmax attention mass placed by `query_pos` onto each token span
        `[start, end)` averaged across `layer_indices` (default middle third of layers) and heads.
        """
        if not attentions or not span_map:
            return {}

        num_layers = len(attentions)
        if layer_indices is None:
            start_l = max(0, num_layers // 3)
            end_l = max(start_l + 1, (2 * num_layers) // 3)
            selected_layers = list(range(start_l, min(num_layers, end_l)))
        else:
            selected_layers = [l_i for l_i in layer_indices if 0 <= l_i < num_layers]

        if not selected_layers:
            return {}

        span_sums: Dict[str, float] = {k: 0.0 for k in span_map}
        for l_i in selected_layers:
            # attn shape: [B, H, Q, K]
            attn_l = attentions[l_i].detach().float()
            q_vec = attn_l[batch_index, :, query_pos, :].mean(dim=0)  # [K]
            k_len = int(q_vec.size(0))
            for span_name, (s_start, s_end) in span_map.items():
                lo = max(0, min(k_len, int(s_start)))
                hi = max(lo, min(k_len, int(s_end)))
                if hi > lo:
                    span_sums[span_name] += float(q_vec[lo:hi].sum().item())

        denom = float(len(selected_layers))
        return {
            name: round(val / denom, 6) for name, val in span_sums.items()
        }

    @staticmethod
    def compute_first_token_kl(
        logits_baseline: torch.Tensor,
        logits_steered: torch.Tensor,
    ) -> List[float]:
        """
        Computes exact `D_KL(P_baseline || P_steered)` in nats for each batch row.
        Supports shapes `[V]` or `[B, V]`.
        """
        lb = logits_baseline.detach().float()
        ls = logits_steered.detach().float()
        if lb.dim() == 1:
            lb = lb.unsqueeze(0)
            ls = ls.unsqueeze(0)

        p_base = F.softmax(lb, dim=-1).clamp(min=1e-12)
        p_steer = F.softmax(ls, dim=-1).clamp(min=1e-12)
        kl = torch.sum(p_base * (torch.log(p_base) - torch.log(p_steer)), dim=-1)
        return [round(max(0.0, float(v)), 6) for v in kl.cpu().tolist()]
