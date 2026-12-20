"""
Analytical Two-Asset / Stone-Geary Benchmark Policy (`closed_form`).

Establishes the non-LLM deterministic behavioral comparator operating on the exact
same CDA order book and Two-Asset balance sheet as LLM conditions.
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
from neuropolis.policies.zero_intelligence import _quantize_price


@register_plugin(PluginNamespace.POLICIES, "closed_form")
class ClosedFormPolicy:
    """Deterministic analytical Two-Asset household policy implementing `IPolicy`."""

    plugin_name: str = "closed_form"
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
            anchor = (
                c_snap.mid_price or c_snap.last_trade_price or c_snap.prior_close_price
            )
            spendable = max(0.0, sheet.liquid_cash - sheet.borrowing_limit_b_bar)

            if (
                sheet.consumable_inventory < 1.5
                and spendable < anchor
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
                # Cross attractive resting bids (>= 95% anchor) symmetrically with buy-side crossing
                if c_snap.best_bid is not None and c_snap.best_bid >= 0.95 * anchor:
                    ask_raw = c_snap.best_bid
                elif c_snap.best_bid is not None:
                    ask_raw = max(c_snap.best_bid + 0.10, anchor * 1.02)
                else:
                    ask_raw = anchor * 1.02
                ask_p = _quantize_price(ask_raw, tick_size=self.tick_size)
                qty = min(2.0, max(1.0, round(sheet.consumable_inventory - 1.5, 2)))
                actions.append(
                    Stage2ActionPayload(
                        action_type=AgentActionType.PLACE_ORDER,
                        asset=AssetType.CONSUMABLE,
                        side=OrderSide.ASK,
                        order_type=OrderType.LIMIT,
                        limit_price=ask_p,
                        quantity=qty,
                    )
                )
                continue

            if sheet.consumable_inventory < 2.5 and spendable >= 5.0:
                target_bid = (
                    c_snap.best_ask if c_snap.best_ask is not None else anchor * 1.04
                )
                bid_p = _quantize_price(
                    min(spendable, target_bid), tick_size=self.tick_size
                )
                if bid_p >= 0.50 and spendable >= bid_p:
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

            invest_cost = obs.economy_params.capital_unit_par_value + obs.kmv_one_unit_fee
            if (
                sheet.consumable_inventory >= 2.5
                and sheet.liquid_cash > invest_cost + 5.0 * sheet.periodic_obligation_r
            ):
                actions.append(
                    Stage2ActionPayload(
                        action_type=AgentActionType.INVEST_CAPITAL,
                        asset=AssetType.CAPITAL,
                        capital_transfer_units=1.0,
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
