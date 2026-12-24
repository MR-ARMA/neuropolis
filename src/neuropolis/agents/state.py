"""
Agent Observation Packet & Normalized Numeric Feature Vector Builder (`ObservationBuilder`).

Packages both structured domain state (for `IPromptBuilder` / `IBrain`) and a fixed-width
dense numeric vector `obs_vec` (`OBS_FEATURE_DIM = 16`) so RL/MARL policies plug cleanly
over any brain with zero core engine changes.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from neuropolis.core.contracts import (
    AssetType,
    CDAOrder,
    HouseholdBalanceSheet,
    ObservationPacket,
    OrderBookSnapshot,
    TwoAssetEconomyConfig,
)
from neuropolis.economics.physics.two_asset_kmv import TwoAssetAccounting

OBS_FEATURE_DIM: int = 16


class ObservationBuilder:
    """Constructs immutable `ObservationPacket` snapshots for living agents."""

    @staticmethod
    def build_observation(
        tick: int,
        sheet: HouseholdBalanceSheet,
        board_snapshots: Dict[AssetType, OrderBookSnapshot],
        open_orders: List[CDAOrder],
        peer_directory: List[Tuple[str, float, int]],
        economy_cfg: TwoAssetEconomyConfig,
    ) -> ObservationPacket:
        kmv_fee_1u = TwoAssetAccounting.compute_kmv_adjustment_cost_cash(
            1.0, sheet.illiquid_capital, economy_cfg
        )
        c_snap = board_snapshots.get(AssetType.CONSUMABLE)
        c_anchor = (
            (c_snap.last_trade_price or c_snap.mid_price or c_snap.prior_close_price)
            if c_snap is not None
            else 12.0
        )
        c_anchor_safe = max(0.5, float(c_anchor))
        c_bid_rel = (
            float(c_snap.best_bid) / c_anchor_safe
            if (c_snap is not None and c_snap.best_bid is not None)
            else 0.0
        )
        c_ask_rel = (
            float(c_snap.best_ask) / c_anchor_safe
            if (c_snap is not None and c_snap.best_ask is not None)
            else 0.0
        )
        c_vol_norm = (
            min(1.0, float(c_snap.tick_volume) / 20.0) if c_snap is not None else 0.0
        )
        spendable = max(0.0, sheet.liquid_cash - sheet.borrowing_limit_b_bar)

        obs_vec: List[float] = [
            round(sheet.liquid_cash / 100.0, 6),
            round(sheet.escrow_cash / 100.0, 6),
            round(spendable / 100.0, 6),
            round(sheet.illiquid_capital / 10.0, 6),
            round(sheet.consumable_inventory / 10.0, 6),
            round(sheet.base_wage / 25.0, 6),
            round(sheet.periodic_obligation_r / 25.0, 6),
            round(sheet.base_consumable_production_q / 10.0, 6),
            round(sheet.needs.health, 6),
            round(sheet.needs.composite_stress, 6),
            round(min(1.0, sheet.needs.subsistence_deficit_streak / 5.0), 6),
            round(c_anchor_safe / 50.0, 6),
            round(c_bid_rel, 6),
            round(c_ask_rel, 6),
            round(c_vol_norm, 6),
            round(min(1.0, len(open_orders) / 5.0), 6),
        ]

        return ObservationPacket(
            tick=int(tick),
            agent_id=sheet.agent_id,
            balance_sheet=sheet.model_copy(deep=True),
            board_snapshots={k: v.model_copy(deep=True) for k, v in board_snapshots.items()},
            open_orders=[o.model_copy(deep=True) for o in open_orders],
            peer_directory=list(peer_directory),
            kmv_one_unit_fee=kmv_fee_1u,
            economy_params=economy_cfg,
            obs_vec=obs_vec,
        )
