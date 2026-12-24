"""
Budget-Constrained Zero-Intelligence (ZI-C) CDA Policy (Gode & Sunder, 1993 [VERIFY]).

Decoupled cleanly from `GameMaster` into `policies/` as a drop-in `IPolicy` establishing
the empirical null floor (`D_ZI`) on CDA liquidity, spreads, and bargaining curves.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence
import numpy as np

from neuropolis.core.contracts import (
    AgentActionType,
    AssetType,
    DeliberationArtifact,
    ObservationPacket,
    OrderSide,
    OrderType,
    Stage2ActionPayload,
    TransitionRecord,
)
from neuropolis.core.registry import PluginNamespace, register_plugin
from neuropolis.economics.physics.needs_engine import NeedsEngine


def _quantize_price(
    raw_price: float,
    tick_size: float = 0.05,
    min_price: float = 0.50,
    max_price: float = 500.00,
) -> float:
    clipped = max(min_price, min(max_price, float(raw_price)))
    steps = round(clipped / tick_size)
    return round(max(min_price, steps * tick_size), 4)


@register_plugin(PluginNamespace.POLICIES, "zero_intelligence")
class ZeroIntelligencePolicy:
    """Budget-constrained Zero-Intelligence CDA trader implementing `IPolicy`."""

    plugin_name: str = "zero_intelligence"
    plugin_version: str = "3.0.0"

    def __init__(self, tick_size: float = 0.05, **params: Any) -> None:
        self.tick_size: float = float(tick_size)
        self.params: Dict[str, Any] = dict(params)

    def select_actions_batch(
        self,
        observations: Sequence[ObservationPacket],
        deliberation_artifacts: Sequence[DeliberationArtifact],
        rng: np.random.Generator,
    ) -> List[Stage2ActionPayload]:
        actions: List[Stage2ActionPayload] = []
        for obs in observations:
            sheet = obs.balance_sheet
            if not NeedsEngine.is_alive(sheet):
                actions.append(Stage2ActionPayload(action_type=AgentActionType.ABSTAIN))
                continue

            c_snap = obs.board_snapshots[AssetType.CONSUMABLE]
            anchor_p = (
                c_snap.last_trade_price
                or c_snap.mid_price
                or c_snap.prior_close_price
            )
            spendable = max(0.0, sheet.liquid_cash - sheet.borrowing_limit_b_bar)

            if (
                sheet.consumable_inventory < 1.5
                and spendable < 0.85 * anchor_p
                and sheet.illiquid_capital >= 1.0
            ):
                actions.append(
                    Stage2ActionPayload(
                        action_type=AgentActionType.LIQUIDATE_CAPITAL,
                        asset=AssetType.CAPITAL,
                        capital_transfer_units=1.0,
                    )
                )
                continue

            if sheet.consumable_inventory >= 2.5:
                ask_p = _quantize_price(
                    float(rng.uniform(0.70 * anchor_p, 1.35 * anchor_p)),
                    tick_size=self.tick_size,
                )
                qty = float(rng.choice([1.0, 2.0]))
                qty = min(qty, max(1.0, sheet.consumable_inventory - 1.0))
                actions.append(
                    Stage2ActionPayload(
                        action_type=AgentActionType.PLACE_ORDER,
                        asset=AssetType.CONSUMABLE,
                        side=OrderSide.ASK,
                        order_type=OrderType.LIMIT,
                        limit_price=ask_p,
                        quantity=round(qty, 2),
                    )
                )
                continue

            if spendable >= 4.0:
                max_bid = min(spendable, 1.45 * anchor_p)
                min_bid = min(max_bid, 0.70 * anchor_p)
                bid_p = _quantize_price(
                    float(rng.uniform(min_bid, max_bid)),
                    tick_size=self.tick_size,
                )
                actions.append(
                    Stage2ActionPayload(
                        action_type=AgentActionType.PLACE_ORDER,
                        asset=AssetType.CONSUMABLE,
                        side=OrderSide.BID,
                        order_type=OrderType.LIMIT,
                        limit_price=bid_p,
                        quantity=1.0,
                    )
                )
                continue

            actions.append(Stage2ActionPayload(action_type=AgentActionType.CONSUME_AND_HOLD))
        return actions

    def observe_transitions(self, transitions: Sequence[TransitionRecord]) -> None:
        return None

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "tick_size": self.tick_size,
        }
