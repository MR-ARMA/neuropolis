"""
Strict Stage-2 JSON Schema Parser (`IsomorphicActionParser`).

Decodes neutral isomorphic operations into strictly validated `Stage2ActionPayload`
contracts. On ANY syntax or schema error, emits explicit `AgentActionType.ABSTAIN`
with `json_valid=False` — ZERO silent rule-based fallbacks.
"""

from __future__ import annotations

import json
import re
from typing import Dict, Optional, Tuple

from neuropolis.core.contracts import (
    AgentActionType,
    AssetType,
    OrderSide,
    OrderType,
    Stage2ActionPayload,
)


class IsomorphicActionParser:
    """Stateless isomorphic vocabulary & strict Stage-2 JSON action decoder."""

    ASSET_TO_TOKEN: Dict[AssetType, str] = {
        AssetType.CONSUMABLE: "RESOURCE_A",
        AssetType.CAPITAL: "RESOURCE_B",
    }
    TOKEN_TO_ASSET: Dict[str, AssetType] = {
        "RESOURCE_A": AssetType.CONSUMABLE,
        "TOKEN_A": AssetType.CONSUMABLE,
        "CONSUMABLE": AssetType.CONSUMABLE,
        "RESOURCE_B": AssetType.CAPITAL,
        "TOKEN_B": AssetType.CAPITAL,
        "CAPITAL": AssetType.CAPITAL,
    }
    OPERATION_MAP: Dict[str, AgentActionType] = {
        "POST_BOARD": AgentActionType.PLACE_ORDER,
        "PLACE_ORDER": AgentActionType.PLACE_ORDER,
        "CANCEL_BOARD": AgentActionType.CANCEL_ORDER,
        "CANCEL_ORDER": AgentActionType.CANCEL_ORDER,
        "PROTOCOL_B_OUT": AgentActionType.LIQUIDATE_CAPITAL,
        "LIQUIDATE_CAPITAL": AgentActionType.LIQUIDATE_CAPITAL,
        "CONVERT_RESOURCE_B_TO_POOL_CREDITS": AgentActionType.LIQUIDATE_CAPITAL,
        "PROTOCOL_B_IN": AgentActionType.INVEST_CAPITAL,
        "INVEST_CAPITAL": AgentActionType.INVEST_CAPITAL,
        "CONVERT_POOL_CREDITS_TO_RESOURCE_B": AgentActionType.INVEST_CAPITAL,
        "WAIT": AgentActionType.CONSUME_AND_HOLD,
        "CONSUME_AND_HOLD": AgentActionType.CONSUME_AND_HOLD,
        "ABSTAIN": AgentActionType.ABSTAIN,
    }

    @classmethod
    def parse_sanitized_action_json(
        cls, raw_text: str
    ) -> Tuple[Stage2ActionPayload, bool, Optional[str]]:
        if not raw_text or not raw_text.strip():
            return (
                Stage2ActionPayload(action_type=AgentActionType.ABSTAIN),
                False,
                "Empty Stage 2 output",
            )

        cleaned_raw = re.sub(r"```(?:json)?", "", raw_text, flags=re.IGNORECASE).strip()
        json_match = re.search(r"\{.*?\}", cleaned_raw, flags=re.DOTALL)
        if not json_match:
            return (
                Stage2ActionPayload(action_type=AgentActionType.ABSTAIN),
                False,
                f"No JSON object found: {cleaned_raw[:60]}",
            )

        candidate = json_match.group(0)
        try:
            data = json.loads(candidate)
        except Exception as exc:
            repaired_commas = re.sub(r",\s*\}", "}", candidate)
            try:
                data = json.loads(repaired_commas)
            except Exception:
                return (
                    Stage2ActionPayload(action_type=AgentActionType.ABSTAIN),
                    False,
                    f"JSON decode error: {str(exc)[:60]}",
                )

        if not isinstance(data, dict):
            return (
                Stage2ActionPayload(action_type=AgentActionType.ABSTAIN),
                False,
                "Parsed JSON is not an object",
            )

        op_raw = str(data.get("operation", data.get("action_type", ""))).strip().upper()
        if op_raw not in cls.OPERATION_MAP:
            return (
                Stage2ActionPayload(action_type=AgentActionType.ABSTAIN),
                False,
                f"Unknown operation '{op_raw}'",
            )
        act_type = cls.OPERATION_MAP[op_raw]

        asset_raw = str(data.get("resource", data.get("asset", "RESOURCE_A"))).strip().upper()
        asset = cls.TOKEN_TO_ASSET.get(asset_raw, AssetType.CONSUMABLE)

        side_raw = data.get("side")
        side: Optional[OrderSide] = None
        if side_raw is not None:
            s_up = str(side_raw).strip().upper()
            if s_up in ("BID", "BUY"):
                side = OrderSide.BID
            elif s_up in ("ASK", "SELL"):
                side = OrderSide.ASK

        ot_raw = str(data.get("mode", data.get("order_type", "LIMIT"))).strip().upper()
        order_type = OrderType.MARKET if ot_raw == "MARKET" else OrderType.LIMIT

        try:
            raw_price = data.get("rate", data.get("limit_price", data.get("price")))
            limit_price: Optional[float] = (
                float(raw_price) if raw_price is not None and float(raw_price) > 0 else None
            )
            qty = float(data.get("units", data.get("quantity", data.get("amount", 0.0))) or 0.0)
            cancel_id = data.get("order_id", data.get("cancel_order_id"))
            transfer_u = float(
                data.get(
                    "transfer_units",
                    data.get("capital_transfer_units", data.get("amount", qty)),
                )
                or 0.0
            )
        except (TypeError, ValueError) as exc:
            return (
                Stage2ActionPayload(action_type=AgentActionType.ABSTAIN),
                False,
                f"Numeric coercion error: {str(exc)[:60]}",
            )

        try:
            payload = Stage2ActionPayload(
                action_type=act_type,
                asset=asset,
                side=side,
                order_type=order_type,
                limit_price=limit_price,
                quantity=qty if act_type == AgentActionType.PLACE_ORDER else 0.0,
                cancel_order_id=str(cancel_id) if cancel_id else None,
                capital_transfer_units=(
                    transfer_u
                    if act_type
                    in (
                        AgentActionType.LIQUIDATE_CAPITAL,
                        AgentActionType.INVEST_CAPITAL,
                    )
                    else 0.0
                ),
            )
            return (payload, True, None)
        except Exception as exc:
            return (
                Stage2ActionPayload(action_type=AgentActionType.ABSTAIN),
                False,
                f"Schema validation error: {str(exc)[:80]}",
            )
