"""
Deterministic Token Span Indexer (`TokenSpanIndexer`).

Maps semantic character sections (`SPAN_SINK`, `SPAN_DRIVES_AND_FINANCE`,
`SPAN_EXCHANGE_BOARD`, `SPAN_RECALLED_LOGS`) into exact post-truncation token intervals
`(start_tok, end_tok)` consumed by `pasta`, `pasta_dynamic`, `additive_span`, and
`shadow_measure`.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple


class TokenSpanIndexer:
    """Computes aligned token-index intervals for named prompt sections."""

    @staticmethod
    def map_char_spans_to_token_spans(
        full_text: str,
        char_spans: Dict[str, Tuple[int, int]],
        tokenizer: Optional[Any] = None,
        max_tokens: int = 1024,
    ) -> Dict[str, Tuple[int, int]]:
        if not full_text:
            return {}

        if tokenizer is None:
            # Deterministic approximate character->token mapping when tokenizer is unavailable
            total_chars = max(1, len(full_text))
            est_tokens = max(2, min(max_tokens, len(full_text.split()) + 2))
            mapped: Dict[str, Tuple[int, int]] = {"SPAN_SINK": (0, 1)}
            for name, (c_lo, c_hi) in char_spans.items():
                t_lo = max(0, min(est_tokens - 1, int((c_lo / total_chars) * est_tokens)))
                t_hi = max(t_lo + 1, min(est_tokens, int((c_hi / total_chars) * est_tokens)))
                mapped[name] = (t_lo, t_hi)
            return mapped

        # Prefer exact HF fast-tokenizer offset_mapping when supported
        try:
            enc = tokenizer(
                full_text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=max_tokens,
                add_special_tokens=True,
            )
            offsets = enc.get("offset_mapping")
            if offsets is not None and len(offsets) > 0:
                seq_len = len(offsets)
                out: Dict[str, Tuple[int, int]] = {"SPAN_SINK": (0, 1)}
                for name, (c_lo, c_hi) in char_spans.items():
                    tok_indices = [
                        t_i
                        for t_i, (o_lo, o_hi) in enumerate(offsets)
                        if o_hi > o_lo and o_hi > c_lo and o_lo < c_hi
                    ]
                    if tok_indices:
                        out[name] = (tok_indices[0], min(seq_len, tok_indices[-1] + 1))
                return out
        except Exception:
            pass

        # Fallback for slow or tiny CI tokenizers without `offset_mapping`
        enc_plain = tokenizer(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=max_tokens,
            add_special_tokens=True,
        )
        seq_len = int(enc_plain["input_ids"].shape[-1])
        total_chars = max(1, len(full_text))
        fallback: Dict[str, Tuple[int, int]] = {"SPAN_SINK": (0, 1)}
        for name, (c_lo, c_hi) in char_spans.items():
            t_lo = max(0, min(seq_len - 1, int((c_lo / total_chars) * seq_len)))
            t_hi = max(t_lo + 1, min(seq_len, int((c_hi / total_chars) * seq_len)))
            fallback[name] = (t_lo, t_hi)
        return fallback
