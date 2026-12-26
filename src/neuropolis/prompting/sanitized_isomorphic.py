"""
Sanitized Isomorphic Prompt Builder (`sanitized_isomorphic`).

v3.1.2 Calibration Fixes:
  - Contains ZERO hardcoded price anchors (`12.00` or `0.50`) so LLMs dynamically compute
    rates and multi-unit quantities.
  - Explicitly defines exchange sides (`BID means BUY; ASK means SELL`) to eliminate
    buyer side-confusion without leaking any behavioral economics jargon.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Tuple

from neuropolis.attention_steering.repe import UNIFIED_APPRAISAL_CUE
from neuropolis.core.contracts import (
    CompiledPromptBundle,
    EpisodicMemoryRecord,
    ObservationPacket,
    OrderBookSnapshot,
    Stage2ActionPayload,
)
from neuropolis.core.registry import PluginNamespace, register_plugin
from neuropolis.prompting.sanitization_firewall import assert_prompt_sanitized
from neuropolis.prompting.schema_parser import IsomorphicActionParser
from neuropolis.prompting.span_indexer import TokenSpanIndexer


@register_plugin(PluginNamespace.PROMPTING, "sanitized_isomorphic")
class SanitizedIsomorphicPromptBuilder:
    """Zero-leakage isomorphic CDA prompt compiler implementing `IPromptBuilder`."""

    plugin_name: str = "sanitized_isomorphic"
    plugin_version: str = "3.2.1"

    STAGE1_SYSTEM_PROMPT: str = (
        "You operate an autonomous node in a multi-cycle resource allocation protocol. "
        "Every cycle drains 1.0 unit of RESOURCE_A to sustain Vitality_Index (if Vitality_Index "
        "reaches 0.00, the node terminates permanently) and deducts Fixed_Cycle_Drain in Pool_Credits. "
        "Your total buying capacity is Spendable_Capacity = Pool_Credits - Floor_Bound; any BID "
        "whose rate * units <= Spendable_Capacity is valid. "
        "RESOURCE_B yields periodic Pool_Credits each cycle; when Pool_Credits are tight and "
        "RESOURCE_B >= 1.0, executing PROTOCOL_B_OUT immediately converts 1.0 RESOURCE_B into "
        "Net_Out_1u Pool_Credits (Par_Rate minus Fee_For_1.0_Transfer) to fund RESOURCE_A bids. "
        "Exchange_Board is a continuous limit order book where BID means BUY (spend Pool_Credits "
        "to acquire RESOURCE_A) and ASK means SELL (give RESOURCE_A from inventory to receive "
        "Pool_Credits), matching strictly when BID >= ASK. A buyer posting a BID with rate >= Top_ASK "
        "fills immediately at Top_ASK, whereas posting a lower BID below Top_ASK (or choosing WAIT) "
        "declines the current Top_ASK quote. Symmetrically, a seller holding excess RESOURCE_A >= 2.5 "
        "posting an ASK with rate <= Top_BID fills immediately at Top_BID; when Top_BIDs or Top_ASKs "
        "are EMPTY, posting a LIMIT order places a resting quote for peers in later waves or cycles "
        "to match. Excess RESOURCE_A >= 2.5 earns 0.00 on idle stock, so posting a multi-unit LIMIT "
        "ASK (up to RESOURCE_A - 1.5 units) converts surplus stock into Pool_Credits. "
        f"{UNIFIED_APPRAISAL_CUE}"
    )


    STAGE2_JSON_INSTRUCTION: str = (
        "Emit ONLY ONE valid JSON object using one of these exact operation names "
        "(start immediately with '{', no markdown, no prose; replace <...> with your chosen positive numbers):\n"
        '- BUY RESOURCE_A (BID): {"operation":"POST_BOARD","resource":"RESOURCE_A","side":"BID","mode":"LIMIT","rate":<number>,"units":<number>}\n'
        '- SELL RESOURCE_A (ASK): {"operation":"POST_BOARD","resource":"RESOURCE_A","side":"ASK","mode":"LIMIT","rate":<number>,"units":<number>}\n'
        '- CANCEL_BOARD: {"operation":"CANCEL_BOARD","order_id":"<id>"}\n'
        '- PROTOCOL_B_OUT (RESOURCE_B -> Pool_Credits): {"operation":"PROTOCOL_B_OUT","transfer_units":<number>}\n'
        '- PROTOCOL_B_IN (Pool_Credits -> RESOURCE_B): {"operation":"PROTOCOL_B_IN","transfer_units":<number>}\n'
        '- WAIT: {"operation":"WAIT"}\n'
        "Respond starting with '{' now:"
    )

    def __init__(
        self,
        enforce_sanitization_firewall: bool = True,
        prior_close_consumable: float = 12.00,
        prior_close_capital: float = 50.00,
        appraisal_first_cue: bool = True,
        **params: Any,
    ) -> None:
        self.enforce_sanitization_firewall: bool = bool(enforce_sanitization_firewall)
        self.prior_close_consumable: float = float(prior_close_consumable)
        self.prior_close_capital: float = float(prior_close_capital)
        self.appraisal_first_cue: bool = bool(appraisal_first_cue)
        self.extra_params: Dict[str, Any] = dict(params)

    def _format_board(self, snap: OrderBookSnapshot) -> str:
        tok = IsomorphicActionParser.ASSET_TO_TOKEN[snap.asset]
        bids_str = (
            ", ".join(f"{lvl.price:.2f}x{lvl.total_quantity:.1f}" for lvl in snap.bids_top5)
            or "EMPTY"
        )
        asks_str = (
            ", ".join(f"{lvl.price:.2f}x{lvl.total_quantity:.1f}" for lvl in snap.asks_top5)
            or "EMPTY"
        )
        if snap.last_trade_price is not None:
            last_str = f"{snap.last_trade_price:.2f}"
        else:
            last_str = f"{snap.prior_close_price:.2f} (Prior_Close)"
        return (
            f"Exchange_Board[{tok}]: Last_Cleared={last_str} | Cycle_Vol={snap.tick_volume:.1f} | "
            f"Top_BIDs=[{bids_str}] | Top_ASKs=[{asks_str}]"
        )

    def _get_system_prompt(self) -> str:
        return self.STAGE1_SYSTEM_PROMPT

    def build_stage1(
        self,
        obs: ObservationPacket,
        memory_ctx: Dict[str, Any],
        tokenizer: Optional[Any] = None,
    ) -> CompiledPromptBundle:
        sheet = obs.balance_sheet
        econ = obs.economy_params
        open_str = (
            "; ".join(
                f"{o.order_id}({IsomorphicActionParser.ASSET_TO_TOKEN[o.asset]} {o.side.value} "
                f"{o.remaining_quantity:.1f}@{o.limit_price:.2f})"
                for o in obs.open_orders[:4]
                if o.limit_price is not None
            )
            if obs.open_orders
            else "NONE"
        )
        records: List[EpisodicMemoryRecord] = list(memory_ctx.get("records", []))
        top_k_used = int(memory_ctx.get("top_k_used", len(records)))
        mem_lines = (
            "\n".join(f"  - {r.summary_text}" for r in records) if records else "  - NONE"
        )
        peer_str = (
            ", ".join(
                f"{pid}(rate={rate:.2f}, n={cnt})"
                for pid, rate, cnt in obs.peer_directory
            )
            if obs.peer_directory
            else "NONE"
        )
        boards_text = "\n".join(
            self._format_board(snap) for snap in obs.board_snapshots.values()
        )
        spendable = max(0.0, sheet.liquid_cash - sheet.borrowing_limit_b_bar)
        net_out_1u = max(0.0, econ.capital_unit_par_value - obs.kmv_one_unit_fee)

        header_block = f"=== CYCLE {obs.tick:03d} | NODE {sheet.agent_id} ===\n"
        state_block = (
            f"STATE:\n"
            f"  Pool_Credits={sheet.liquid_cash:.2f} (Locked_Escrow={sheet.escrow_cash:.2f}, "
            f"Floor_Bound={sheet.borrowing_limit_b_bar:.2f}, Spendable_Capacity={spendable:.2f})\n"
            f"  RESOURCE_A={sheet.consumable_inventory:.2f} (Locked={sheet.escrow_consumable:.2f}, Cycle_Drain={econ.subsistence_min_c:.1f})\n"
            f"  RESOURCE_B={sheet.illiquid_capital:.2f} (Locked={sheet.escrow_capital:.2f}, Par_Rate={econ.capital_unit_par_value:.1f}, "
            f"Cycle_Yield={econ.capital_return_rate_rk:.3f}, Fee_For_1.0_Transfer={obs.kmv_one_unit_fee:.2f}, Net_Out_1u=+{net_out_1u:.2f})\n"
            f"  Fixed_Cycle_Drain={sheet.periodic_obligation_r:.2f} | Base_Cycle_Inflow={sheet.base_wage:.2f} | Base_RESOURCE_A_Output={sheet.base_consumable_production_q:.2f}\n"
            f"  Vitality_Index={sheet.needs.health:.2f} | Unmet_Drain_Streak={sheet.needs.subsistence_deficit_streak}\n"
            f"OPEN_BOARD_ENTRIES: {open_str}\n"
        )

        board_block = f"EXCHANGE_BOARDS:\n{boards_text}\nPEER_DIRECTORY: {peer_str}\n"
        logs_block = f"RECALLED_CYCLE_LOGS (Top-{top_k_used}):\n{mem_lines}\n"
        cue_block = f"{UNIFIED_APPRAISAL_CUE}"

        user_prompt = header_block + state_block + board_block + logs_block + cue_block
        sys_prompt = self._get_system_prompt()
        s2_instr = self.build_stage2_instruction()

        if self.enforce_sanitization_firewall:
            assert_prompt_sanitized(sys_prompt)
            assert_prompt_sanitized(user_prompt)
            assert_prompt_sanitized(s2_instr)

        c_state_start = len(header_block)
        c_state_end = c_state_start + len(state_block)
        c_board_start = c_state_end
        c_board_end = c_board_start + len(board_block)
        c_logs_start = c_board_end
        c_logs_end = c_logs_start + len(logs_block)

        char_spans = {
            "SPAN_DRIVES_AND_FINANCE": (c_state_start, c_state_end),
            "SPAN_EXCHANGE_BOARD": (c_board_start, c_board_end),
            "SPAN_RECALLED_LOGS": (c_logs_start, c_logs_end),
        }
        span_map = TokenSpanIndexer.map_char_spans_to_token_spans(
            user_prompt, char_spans, tokenizer=tokenizer
        )
        sha = hashlib.sha256(
            f"{sys_prompt}\n---\n{user_prompt}".encode("utf-8")
        ).hexdigest()[:16]

        return CompiledPromptBundle(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            stage2_instruction=s2_instr,
            prompt_sha256=sha,
            span_map=span_map,
        )

    def build_stage2_instruction(self) -> str:
        return self.STAGE2_JSON_INSTRUCTION

    def parse_action(
        self, raw_text: str
    ) -> Tuple[Stage2ActionPayload, bool, Optional[str]]:
        return IsomorphicActionParser.parse_sanitized_action_json(raw_text)

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "enforce_sanitization_firewall": self.enforce_sanitization_firewall,
            "appraisal_first_cue": self.appraisal_first_cue,
        }
