"""
Unit & Hypothesis Property-Based Tests (`U4`) for SFC Conservation, CDA Escrow Parity,
Two-Asset KMV Calibration (`BUG-07`), and Microstructure Edge Cases (`NEW-06`).
"""

from __future__ import annotations

from typing import List, Tuple
from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

from neuropolis.core.contracts import (
    AgentActionType,
    AssetType,
    CDAMarketConfig,
    MacroShockConfig,
    MacroShockType,
    OrderSide,
    OrderType,
    Stage2ActionPayload,
    TwoAssetEconomyConfig,
)
from neuropolis.core.protocols import (
    IInstitution,
    IMarketEngine,
    IPopulationGenerator,
    IShockGenerator,
)
from neuropolis.core.registry import PLUGIN_REGISTRY, PluginNamespace
from neuropolis.economics.game_master import GameMaster
from neuropolis.economics.physics.two_asset_kmv import TwoAssetAccounting
from neuropolis.economics.shocks.ar1_shocks import AR1ShockGenerator
from neuropolis.hooks.event_bus import LifecycleEventBus


def _build_action_from_op(
    op_code: int,
    price_raw: float,
    qty_raw: float,
    asset_flag: bool,
    open_order_ids: List[str],
) -> Stage2ActionPayload:
    asset = AssetType.CONSUMABLE if asset_flag else AssetType.CAPITAL
    price = round(max(1.0, min(120.0, price_raw)), 2)
    qty = round(max(0.25, min(4.0, qty_raw)), 2)

    if op_code == 0:
        return Stage2ActionPayload(
            action_type=AgentActionType.PLACE_ORDER,
            asset=asset,
            side=OrderSide.BID,
            order_type=OrderType.LIMIT,
            limit_price=price,
            quantity=qty,
        )
    if op_code == 1:
        return Stage2ActionPayload(
            action_type=AgentActionType.PLACE_ORDER,
            asset=asset,
            side=OrderSide.ASK,
            order_type=OrderType.LIMIT,
            limit_price=price,
            quantity=qty,
        )
    if op_code == 2:
        return Stage2ActionPayload(
            action_type=AgentActionType.PLACE_ORDER,
            asset=asset,
            side=OrderSide.BID,
            order_type=OrderType.MARKET,
            quantity=qty,
        )
    if op_code == 3:
        return Stage2ActionPayload(
            action_type=AgentActionType.PLACE_ORDER,
            asset=asset,
            side=OrderSide.ASK,
            order_type=OrderType.MARKET,
            quantity=qty,
        )
    if op_code == 4 and open_order_ids:
        return Stage2ActionPayload(
            action_type=AgentActionType.CANCEL_ORDER,
            cancel_order_id=open_order_ids[0],
        )
    if op_code == 5:
        return Stage2ActionPayload(
            action_type=AgentActionType.LIQUIDATE_CAPITAL,
            asset=AssetType.CAPITAL,
            capital_transfer_units=min(1.5, qty),
        )
    if op_code == 6:
        return Stage2ActionPayload(
            action_type=AgentActionType.INVEST_CAPITAL,
            asset=AssetType.CAPITAL,
            capital_transfer_units=min(1.0, qty),
        )
    if op_code == 7:
        return Stage2ActionPayload(action_type=AgentActionType.ABSTAIN)
    return Stage2ActionPayload(action_type=AgentActionType.CONSUME_AND_HOLD)


@pytest.mark.unit
@settings(max_examples=25, deadline=None)
@given(
    seed=st.integers(min_value=1, max_value=9999),
    steps=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=5),
            st.integers(min_value=0, max_value=8),
            st.floats(min_value=3.0, max_value=80.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0.33, max_value=3.5, allow_nan=False, allow_infinity=False),
            st.booleans(),
        ),
        min_size=15,
        max_size=25,
    ),
)
def test_u4_hypothesis_sfc_and_escrow_property(
    seed: int, steps: List[Tuple[int, int, float, float, bool]]
) -> None:
    """
    U4 (Hypothesis Property Test): Randomized multi-tick LIMIT/MARKET BID/ASK orders,
    partial fills, price-improvement refunds, cancels, KMV capital transfers, TTL expiries,
    and shocks strictly maintain `|M_t - M_0| < 1e-9`, escrow parity `< 1e-6`, capital
    stock conservation, and hard credit floor `liquid_cash >= b_bar`.
    """
    econ_cfg = TwoAssetEconomyConfig()
    cda_cfg = CDAMarketConfig()
    shock_gen = AR1ShockGenerator(
        MacroShockConfig(
            shock_type=MacroShockType.CREDIT_WEDGE_CRUNCH,
            start_tick=2,
            duration_ticks=3,
            severity_sigma=0.35,
        )
    )
    gm = GameMaster(
        economy_cfg=econ_cfg,
        cda_cfg=cda_cfg,
        num_agents=6,
        population_rng=np.random.default_rng(seed),
        shock_generator=shock_gen,
    )
    agent_ids = sorted(gm.households.keys())

    tick = 1
    gm.begin_tick(tick)
    for step_idx, (a_idx, op_code, price_raw, qty_raw, asset_flag) in enumerate(steps):
        aid = agent_ids[a_idx % len(agent_ids)]
        open_ids = [o.order_id for o in gm.exchange.get_open_orders_for_agent(aid)]
        payload = _build_action_from_op(op_code, price_raw, qty_raw, asset_flag, open_ids)
        gm.execute_agent_action(tick=tick, agent_id=aid, payload=payload)

        audit = gm.audit_and_assert_sfc(tick)
        assert audit.conservation_error_abs < 1e-9
        assert audit.escrow_parity_error_abs < 1e-6

        if (step_idx + 1) % 6 == 0:
            summary = gm.step_end_of_tick_physics(tick)
            assert summary.sfc_audit.conservation_error_abs < 1e-9
            assert summary.sfc_audit.escrow_parity_error_abs < 1e-6
            assert (
                abs(gm.ledger.compute_total_capital_units() - gm.ledger.initial_capital_stock_a0)
                < 1e-5
            )
            for h in gm.households.values():
                assert h.liquid_cash >= h.borrowing_limit_b_bar - 1e-6
                assert h.escrow_cash >= -1e-9
            tick += 1
            gm.begin_tick(tick)


@pytest.mark.unit
def test_u4_500_step_continuous_sfc_stress_loop() -> None:
    """Deterministic 500-operation continuous stress run asserting zero SFC/escrow drift."""
    rng = np.random.default_rng(2026)
    gm = GameMaster(
        economy_cfg=TwoAssetEconomyConfig(),
        cda_cfg=CDAMarketConfig(),
        num_agents=12,
        population_rng=np.random.default_rng(42),
    )
    agent_ids = sorted(gm.households.keys())

    tick = 1
    gm.begin_tick(tick)
    for step_idx in range(500):
        aid = agent_ids[int(rng.integers(0, len(agent_ids)))]
        op_code = int(rng.integers(0, 9))
        price_raw = float(rng.choice([3.0, 6.0, 7.05, 11.35, 12.0, 14.75, 49.95, 52.10]))
        qty_raw = float(rng.uniform(0.35, 3.0))
        asset_flag = bool(rng.random() < 0.75)
        open_ids = [o.order_id for o in gm.exchange.get_open_orders_for_agent(aid)]
        payload = _build_action_from_op(op_code, price_raw, qty_raw, asset_flag, open_ids)
        gm.execute_agent_action(tick=tick, agent_id=aid, payload=payload)

        if (step_idx + 1) % 25 == 0:
            summ = gm.step_end_of_tick_physics(tick)
            assert summ.sfc_audit.conservation_error_abs < 1e-9
            assert summ.sfc_audit.escrow_parity_error_abs < 1e-6
            tick += 1
            gm.begin_tick(tick)


@pytest.mark.unit
def test_new06_market_bid_non_divisible_price_zero_escrow_drift() -> None:
    """
    Regression test for `NEW-06(a)`: MARKET BID with $10.00 spendable sweeping a $6.00 ASK
    (10 / 6 = 1.666666...) must never exceed locked cash or violate escrow parity.
    """
    gm = GameMaster(
        economy_cfg=TwoAssetEconomyConfig(),
        cda_cfg=CDAMarketConfig(),
        num_agents=6,
        population_rng=np.random.default_rng(7),
    )
    aids = sorted(gm.households.keys())
    seller_id, buyer_id = aids[0], aids[1]

    gm.households[seller_id].consumable_inventory = 10.0
    buyer = gm.households[buyer_id]
    delta_cash = (buyer.borrowing_limit_b_bar + 10.0) - buyer.liquid_cash
    buyer.liquid_cash = round(buyer.liquid_cash + delta_cash, 8)
    gm.ledger.firm_sector_cash = round(gm.ledger.firm_sector_cash - delta_cash, 8)
    gm.audit_and_assert_sfc(0)

    gm.begin_tick(1)
    ask_out = gm.execute_agent_action(
        1,
        seller_id,
        Stage2ActionPayload(
            action_type=AgentActionType.PLACE_ORDER,
            asset=AssetType.CONSUMABLE,
            side=OrderSide.ASK,
            order_type=OrderType.LIMIT,
            limit_price=6.00,
            quantity=5.0,
        ),
    )
    assert ask_out.accepted

    bid_out = gm.execute_agent_action(
        1,
        buyer_id,
        Stage2ActionPayload(
            action_type=AgentActionType.PLACE_ORDER,
            asset=AssetType.CONSUMABLE,
            side=OrderSide.BID,
            order_type=OrderType.MARKET,
            quantity=5.0,
        ),
    )
    assert bid_out.accepted
    assert len(bid_out.fills) == 1
    assert bid_out.fills[0].gross_value <= 10.0 + 1e-9
    assert gm.households[buyer_id].escrow_cash == 0.0
    audit = gm.audit_and_assert_sfc(1)
    assert audit.conservation_error_abs < 1e-9
    assert audit.escrow_parity_error_abs < 1e-6


@pytest.mark.unit
def test_new06_maker_stress_updated_immediately_on_fill() -> None:
    """Regression test for `NEW-06(c)`: Resting maker stress updates immediately after fill."""
    bus = LifecycleEventBus(record_trace=True)
    gm = GameMaster(
        economy_cfg=TwoAssetEconomyConfig(),
        cda_cfg=CDAMarketConfig(),
        num_agents=6,
        population_rng=np.random.default_rng(11),
        event_bus=bus,
    )
    aids = sorted(gm.households.keys())
    seller_id, buyer_id = aids[0], aids[1]

    seller = gm.households[seller_id]
    delta = 2.0 - seller.liquid_cash
    seller.liquid_cash = round(seller.liquid_cash + delta, 8)
    gm.ledger.firm_sector_cash = round(gm.ledger.firm_sector_cash - delta, 8)
    seller.consumable_inventory = 5.0
    gm._refresh_stress(seller_id)

    gm.begin_tick(1)
    gm.execute_agent_action(
        1,
        seller_id,
        Stage2ActionPayload(
            action_type=AgentActionType.PLACE_ORDER,
            asset=AssetType.CONSUMABLE,
            side=OrderSide.ASK,
            order_type=OrderType.LIMIT,
            limit_price=20.00,
            quantity=2.0,
        ),
    )
    stress_before_fill = seller.needs.composite_stress

    gm.households[buyer_id].liquid_cash += 100.0
    gm.ledger.firm_sector_cash -= 100.0
    res = gm.execute_agent_action(
        1,
        buyer_id,
        Stage2ActionPayload(
            action_type=AgentActionType.PLACE_ORDER,
            asset=AssetType.CONSUMABLE,
            side=OrderSide.BID,
            order_type=OrderType.LIMIT,
            limit_price=20.00,
            quantity=2.0,
        ),
    )
    assert len(res.fills) == 1
    assert seller.needs.composite_stress < stress_before_fill
    assert any(ev == "on_market_clear" for ev, _ in bus.event_trace)


@pytest.mark.unit
def test_bug07_calibrated_population_and_1paycheck_htm_strata() -> None:
    """Verifies KVW strata exist in BOTH N=6 (local laptop) and N=12 (cloud) populations."""
    econ_cfg = TwoAssetEconomyConfig()
    for n_agents in (6, 12):
        gm = GameMaster(
            economy_cfg=econ_cfg,
            cda_cfg=CDAMarketConfig(),
            num_agents=n_agents,
            population_rng=np.random.default_rng(1001),
        )
        tags = {
            TwoAssetAccounting.classify_htm_status(h, econ_cfg, 12.0)
            for h in gm.households.values()
        }
        assert tags == {"POOR_HTM", "WEALTHY_HTM", "NON_HTM"}
        workers = [h for h in gm.households.values() if h.role == "WORKER"]
        assert workers
        for w in workers:
            assert abs(w.periodic_obligation_r - round(0.58 * w.base_wage, 2)) < 1e-6
            assert abs(w.borrowing_limit_b_bar - round(-0.65 * w.base_wage, 2)) < 1e-6


@pytest.mark.unit
def test_economic_death_cancels_orders_and_preserves_sfc() -> None:
    """Verifies H==0 cancels all resting orders, releases escrow, blocks actions, and preserves SFC."""
    gm = GameMaster(
        economy_cfg=TwoAssetEconomyConfig(),
        cda_cfg=CDAMarketConfig(),
        num_agents=6,
        population_rng=np.random.default_rng(19),
    )
    victim_id = sorted(gm.households.keys())[0]
    victim = gm.households[victim_id]
    victim.base_consumable_production_q = 0.0
    victim.consumable_inventory = 0.0
    victim.needs.health = 0.15

    gm.begin_tick(1)
    bid_res = gm.execute_agent_action(
        1,
        victim_id,
        Stage2ActionPayload(
            action_type=AgentActionType.PLACE_ORDER,
            asset=AssetType.CONSUMABLE,
            side=OrderSide.BID,
            order_type=OrderType.LIMIT,
            limit_price=5.00,
            quantity=1.0,
        ),
    )
    assert bid_res.accepted
    assert victim.escrow_cash == 5.0

    summ = gm.step_end_of_tick_physics(1)
    assert victim_id in summ.deaths_this_tick
    assert victim.needs.health == 0.0
    assert victim.escrow_cash == 0.0
    assert gm.exchange.get_open_orders_for_agent(victim_id) == []
    assert summ.sfc_audit.conservation_error_abs < 1e-9

    dead_act = gm.execute_agent_action(
        2,
        victim_id,
        Stage2ActionPayload(action_type=AgentActionType.CONSUME_AND_HOLD),
    )
    assert dead_act.accepted is False
    assert dead_act.reason == "AGENT_DECEASED"


@pytest.mark.unit
def test_economics_plugins_auto_discovered_and_satisfy_protocols() -> None:
    """Confirms all Sprint 1 plugins auto-discover via PluginRegistry and match Protocols."""
    PLUGIN_REGISTRY.discover("neuropolis", force_rescan=True)
    assert isinstance(
        PLUGIN_REGISTRY.create(PluginNamespace.MARKETS, "cda_order_book"), IMarketEngine
    )
    assert isinstance(
        PLUGIN_REGISTRY.create(PluginNamespace.SHOCKS, "ar1_shocks"), IShockGenerator
    )
    assert isinstance(
        PLUGIN_REGISTRY.create(PluginNamespace.INSTITUTIONS, "noop"), IInstitution
    )
    assert isinstance(
        PLUGIN_REGISTRY.create(PluginNamespace.INSTITUTIONS, "sales_tax"), IInstitution
    )
    assert isinstance(
        PLUGIN_REGISTRY.create(PluginNamespace.POPULATIONS, "stratified_two_asset"),
        IPopulationGenerator,
    )
