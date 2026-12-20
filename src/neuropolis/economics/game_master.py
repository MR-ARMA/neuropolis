"""
Deterministic Physics, Escrow & SFC Transaction Arbitrator (`GameMaster`).

Strictly decoupled from agent brains and policies (Zero-Intelligence and Closed-Form
policies live inside `policies/`). Composes pluggable `IMarketEngine`, `IShockGenerator`,
`IInstitution` stack, `IPopulationGenerator`, and `SFCLedger`, emitting lifecycle events
across `on_shock`, `on_game_master_validate`, and `on_market_clear`.

Fixes:
  - `NEW-06(c)`: Immediately recomputes `composite_stress` for BOTH taker and resting
    maker counterparties upon every CDA fill.
  - `BUG-06` foundation: Tracks strict prior-tick reference price `prior_tick_ref_price`
    inside `TickMacroSummary` so KKT markup bins never dilute against same-tick mid-prices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence
import uuid
import numpy as np

from neuropolis.core.contracts import (
    AgentActionType,
    AssetType,
    CDAMarketConfig,
    CDAOrder,
    HouseholdBalanceSheet,
    LifecycleEvent,
    MacroShockConfig,
    MasterSimulationConfig,
    OrderBookSnapshot,
    OrderSide,
    OrderType,
    SectoralBalanceAudit,
    Stage2ActionPayload,
    TradeFill,
    TwoAssetEconomyConfig,
)
from neuropolis.core.protocols import (
    IInstitution,
    ILifecycleEventBus,
    IPopulationGenerator,
    IShockGenerator,
)
from neuropolis.economics.institutions.sales_tax import SalesTaxInstitution
from neuropolis.economics.ledger_sfc import SFCLedger
from neuropolis.economics.markets.cda_order_book import (
    ContinuousDoubleAuctionExchange,
    OrderEscrowRelease,
)
from neuropolis.economics.physics.needs_engine import MetabolicStepOutcome, NeedsEngine
from neuropolis.economics.physics.two_asset_kmv import TwoAssetAccounting
from neuropolis.economics.populations.stratified_two_asset import (
    StratifiedTwoAssetPopulation,
)
from neuropolis.economics.shocks.ar1_shocks import AR1ShockGenerator


@dataclass
class ActionExecutionOutcome:
    """Deterministic GameMaster verdict for a single agent's Stage 2 Action."""

    agent_id: str
    action_type: AgentActionType
    accepted: bool
    reason: str
    submitted_order: Optional[CDAOrder] = None
    fills: List[TradeFill] = field(default_factory=list)
    kmv_fee_paid: float = 0.0
    net_cash_delta: float = 0.0


@dataclass
class TickMacroSummary:
    """Immutable end-of-tick environment and SFC telemetry (zero circular spending)."""

    tick: int
    shock_intensity_s: float
    living_agents_count: int
    deaths_this_tick: List[str]
    consumable_book: OrderBookSnapshot
    capital_book: Optional[OrderBookSnapshot]
    prior_tick_ref_price_consumable: float
    fills_this_tick: List[TradeFill]
    consumable_market_frozen: bool
    poor_htm_share: float
    wealthy_htm_share: float
    non_htm_share: float
    realized_consumable_spend_by_agent: Dict[str, float]
    realized_disposable_income_by_agent: Dict[str, float]
    obligation_defaults_this_tick: List[str]
    interest_defaults_this_tick: List[str]
    institution_reports: Dict[str, Any]
    sfc_audit: SectoralBalanceAudit


class GameMaster:
    """Strict SFC Environment Physics & CDA Arbitration Coordinator."""

    def __init__(
        self,
        economy_cfg: TwoAssetEconomyConfig,
        cda_cfg: CDAMarketConfig,
        num_agents: int,
        population_rng: np.random.Generator,
        *,
        exchange: Optional[ContinuousDoubleAuctionExchange] = None,
        shock_generator: Optional[IShockGenerator] = None,
        institutions: Optional[Sequence[IInstitution]] = None,
        population_generator: Optional[IPopulationGenerator] = None,
        event_bus: Optional[ILifecycleEventBus] = None,
    ) -> None:
        self.economy_cfg = economy_cfg
        self.cda_cfg = cda_cfg
        self.event_bus = event_bus

        pop_gen = (
            population_generator
            if population_generator is not None
            else StratifiedTwoAssetPopulation()
        )
        households = pop_gen.generate(num_agents, population_rng, economy_cfg)
        self.ledger = SFCLedger(households=households, economy_cfg=economy_cfg)
        self.exchange = (
            exchange
            if exchange is not None
            else ContinuousDoubleAuctionExchange(config=cda_cfg)
        )
        self.shock_generator: IShockGenerator = (
            shock_generator
            if shock_generator is not None
            else AR1ShockGenerator(config=MacroShockConfig())
        )
        self.institutions: List[IInstitution] = (
            list(institutions)
            if institutions is not None
            else [SalesTaxInstitution(rate=economy_cfg.sales_tax_rate)]
        )

        # Dynamic macro shock state
        self.shock_intensity_s: float = 0.0
        self.current_tfp_a_c: float = economy_cfg.baseline_tfp_a_c
        self.current_capital_yield_mult: float = 1.0
        self.current_credit_wedge_addon: float = 0.0
        self.current_wage_shock_intensity: float = 0.0

        # Prior-tick reference price tracker (eliminates same-tick mid-price dilution, BUG-06)
        self.prior_tick_ref_price_consumable: float = cda_cfg.prior_close_consumable

        # Per-tick realized flow trackers (zero circular MPC)
        self.tick_fills: List[TradeFill] = []
        self.tick_consumable_spend: Dict[str, float] = {
            aid: 0.0 for aid in self.ledger.households
        }
        self.tick_disposable_income: Dict[str, float] = {
            aid: 0.0 for aid in self.ledger.households
        }

        self.audit_and_assert_sfc(tick=0)

    @classmethod
    def from_master_config(
        cls,
        config: MasterSimulationConfig,
        population_rng: np.random.Generator,
        *,
        exchange: Optional[ContinuousDoubleAuctionExchange] = None,
        shock_generator: Optional[IShockGenerator] = None,
        institutions: Optional[Sequence[IInstitution]] = None,
        population_generator: Optional[IPopulationGenerator] = None,
        event_bus: Optional[ILifecycleEventBus] = None,
    ) -> GameMaster:
        econ_sec = config.economics
        eff_shock = shock_generator
        if eff_shock is None:
            eff_shock = AR1ShockGenerator(config=MacroShockConfig(**econ_sec.shock.params))
        return cls(
            economy_cfg=econ_sec.economy,
            cda_cfg=econ_sec.cda,
            num_agents=config.num_agents,
            population_rng=population_rng,
            exchange=exchange,
            shock_generator=eff_shock,
            institutions=institutions,
            population_generator=population_generator,
            event_bus=event_bus,
        )

    # Ergonomic read-through properties delegating to authoritative SFCLedger
    @property
    def households(self) -> Dict[str, HouseholdBalanceSheet]:
        return self.ledger.households

    @property
    def firm_sector_cash(self) -> float:
        return self.ledger.firm_sector_cash

    @property
    def intermediary_cash(self) -> float:
        return self.ledger.intermediary_cash

    @property
    def treasury_cash(self) -> float:
        return self.ledger.treasury_cash

    @property
    def initial_money_supply_m0(self) -> float:
        return self.ledger.initial_money_supply_m0

    def _effective_sales_tax_rate(self) -> float:
        for inst in self.institutions:
            if isinstance(inst, SalesTaxInstitution):
                return inst.effective_tax_rate()
        return self.economy_cfg.sales_tax_rate

    def audit_and_assert_sfc(self, tick: int) -> SectoralBalanceAudit:
        return self.ledger.audit_and_assert_sfc(
            tick=tick,
            exchange_locked_cash=self.exchange.total_exchange_locked_cash(),
        )

    def _apply_escrow_release(self, release: OrderEscrowRelease) -> None:
        if release.cash_to_release > 1e-9:
            self.ledger.release_cash_from_escrow(
                release.agent_id, release.cash_to_release
            )
        if release.asset_units_to_release > 1e-9:
            self.ledger.release_asset_from_escrow(
                release.agent_id, release.asset, release.asset_units_to_release
            )

    def _refresh_stress(self, agent_id: str) -> None:
        sheet = self.ledger.households[agent_id]
        sheet.needs.composite_stress = NeedsEngine.compute_objective_stress(
            sheet, self.economy_cfg
        )

    # ========================================================================
    # 1. TICK START & MACRO SHOCK PROGRESSION
    # ========================================================================

    def begin_tick(self, tick: int) -> Dict[str, float]:
        self.tick_fills = []
        self.tick_consumable_spend = {aid: 0.0 for aid in self.ledger.households}
        self.tick_disposable_income = {aid: 0.0 for aid in self.ledger.households}

        shock_state = self.shock_generator.step(tick)
        self.shock_intensity_s = float(shock_state.get("shock_intensity_s", 0.0))
        self.current_tfp_a_c = round(
            self.economy_cfg.baseline_tfp_a_c
            * float(shock_state.get("tfp_multiplier", 1.0)),
            6,
        )
        self.current_capital_yield_mult = float(
            shock_state.get("capital_yield_mult", 1.0)
        )
        self.current_credit_wedge_addon = float(
            shock_state.get("credit_wedge_addon", 0.0)
        )
        self.current_wage_shock_intensity = float(
            shock_state.get("wage_shock_intensity", 0.0)
        )

        if self.event_bus is not None and self.shock_intensity_s > 0.0:
            self.event_bus.emit(
                LifecycleEvent.ON_SHOCK,
                {"tick": tick, **shock_state},
            )
        return shock_state

    # ========================================================================
    # 2. DETERMINISTIC ACTION ARBITRATION (CDA, CAPITAL TRANSFERS, CANCELS)
    # ========================================================================

    def execute_agent_action(
        self,
        tick: int,
        agent_id: str,
        payload: Stage2ActionPayload,
    ) -> ActionExecutionOutcome:
        sheet = self.ledger.households[agent_id]
        if not NeedsEngine.is_alive(sheet):
            outcome = ActionExecutionOutcome(
                agent_id=agent_id,
                action_type=payload.action_type,
                accepted=False,
                reason="AGENT_DECEASED",
            )
            self._emit_validate_event(tick, outcome)
            return outcome

        if payload.action_type in (
            AgentActionType.CONSUME_AND_HOLD,
            AgentActionType.ABSTAIN,
        ):
            outcome = ActionExecutionOutcome(
                agent_id=agent_id,
                action_type=payload.action_type,
                accepted=True,
                reason=payload.action_type.value,
            )
            self._emit_validate_event(tick, outcome)
            return outcome

        if payload.action_type == AgentActionType.CANCEL_ORDER:
            oid = payload.cancel_order_id or ""
            rel = self.exchange.cancel_order(oid, requesting_agent_id=agent_id)
            if rel is not None:
                self._apply_escrow_release(rel)
                self._refresh_stress(agent_id)
                self.audit_and_assert_sfc(tick)
                outcome = ActionExecutionOutcome(
                    agent_id=agent_id,
                    action_type=AgentActionType.CANCEL_ORDER,
                    accepted=True,
                    reason=f"CANCELLED_{oid}",
                )
            else:
                outcome = ActionExecutionOutcome(
                    agent_id=agent_id,
                    action_type=AgentActionType.CANCEL_ORDER,
                    accepted=False,
                    reason="ORDER_NOT_FOUND_OR_NOT_OWNED",
                )
            self._emit_validate_event(tick, outcome)
            return outcome

        if payload.action_type == AgentActionType.LIQUIDATE_CAPITAL:
            outcome = self._execute_capital_liquidation(tick, sheet, payload)
            self._emit_validate_event(tick, outcome)
            return outcome

        if payload.action_type == AgentActionType.INVEST_CAPITAL:
            outcome = self._execute_capital_investment(tick, sheet, payload)
            self._emit_validate_event(tick, outcome)
            return outcome

        outcome = self._execute_cda_order_submission(tick, sheet, payload)
        self._emit_validate_event(tick, outcome)
        if outcome.fills and self.event_bus is not None:
            self.event_bus.emit(
                LifecycleEvent.ON_MARKET_CLEAR,
                {"tick": tick, "agent_id": agent_id, "fills": outcome.fills},
            )
        return outcome

    def _emit_validate_event(self, tick: int, outcome: ActionExecutionOutcome) -> None:
        if self.event_bus is not None:
            self.event_bus.emit(
                LifecycleEvent.ON_GAME_MASTER_VALIDATE,
                {
                    "tick": tick,
                    "agent_id": outcome.agent_id,
                    "action_type": outcome.action_type.value,
                    "accepted": outcome.accepted,
                    "reason": outcome.reason,
                },
            )

    def _execute_capital_liquidation(
        self,
        tick: int,
        sheet: HouseholdBalanceSheet,
        payload: Stage2ActionPayload,
    ) -> ActionExecutionOutcome:
        units = round(float(payload.capital_transfer_units), 6)
        if units <= 1e-9 or sheet.illiquid_capital + 1e-9 < units:
            return ActionExecutionOutcome(
                agent_id=sheet.agent_id,
                action_type=AgentActionType.LIQUIDATE_CAPITAL,
                accepted=False,
                reason="INSUFFICIENT_ILLIQUID_CAPITAL",
            )
        gross_par = round(units * self.economy_cfg.capital_unit_par_value, 8)
        kmv_fee = TwoAssetAccounting.compute_kmv_adjustment_cost_cash(
            units, sheet.illiquid_capital, self.economy_cfg
        )
        net_cash = round(gross_par - kmv_fee, 8)
        if self.ledger.intermediary_cash < net_cash:
            return ActionExecutionOutcome(
                agent_id=sheet.agent_id,
                action_type=AgentActionType.LIQUIDATE_CAPITAL,
                accepted=False,
                reason="INTERMEDIARY_ILLIQUID",
            )

        self.ledger.settle_capital_liquidation(sheet.agent_id, units, net_cash)
        self._refresh_stress(sheet.agent_id)
        self.audit_and_assert_sfc(tick)
        return ActionExecutionOutcome(
            agent_id=sheet.agent_id,
            action_type=AgentActionType.LIQUIDATE_CAPITAL,
            accepted=True,
            reason=f"LIQUIDATED_{units:.2f}_CAPITAL_NET_${net_cash:.2f}_FEE_${kmv_fee:.2f}",
            kmv_fee_paid=kmv_fee,
            net_cash_delta=net_cash,
        )

    def _execute_capital_investment(
        self,
        tick: int,
        sheet: HouseholdBalanceSheet,
        payload: Stage2ActionPayload,
    ) -> ActionExecutionOutcome:
        units = round(float(payload.capital_transfer_units), 6)
        if units <= 1e-9:
            return ActionExecutionOutcome(
                agent_id=sheet.agent_id,
                action_type=AgentActionType.INVEST_CAPITAL,
                accepted=False,
                reason="INVALID_CAPITAL_UNITS",
            )
        gross_par = round(units * self.economy_cfg.capital_unit_par_value, 8)
        kmv_fee = TwoAssetAccounting.compute_kmv_adjustment_cost_cash(
            units, sheet.illiquid_capital, self.economy_cfg
        )
        total_cost = round(gross_par + kmv_fee, 8)
        spendable = round(sheet.liquid_cash - sheet.borrowing_limit_b_bar, 8)
        if spendable + 1e-9 < total_cost:
            return ActionExecutionOutcome(
                agent_id=sheet.agent_id,
                action_type=AgentActionType.INVEST_CAPITAL,
                accepted=False,
                reason="INSUFFICIENT_LIQUID_CASH_FOR_INVESTMENT",
            )

        self.ledger.settle_capital_investment(sheet.agent_id, units, total_cost)
        self._refresh_stress(sheet.agent_id)
        self.audit_and_assert_sfc(tick)
        return ActionExecutionOutcome(
            agent_id=sheet.agent_id,
            action_type=AgentActionType.INVEST_CAPITAL,
            accepted=True,
            reason=f"INVESTED_{units:.2f}_CAPITAL_COST_${total_cost:.2f}_FEE_${kmv_fee:.2f}",
            kmv_fee_paid=kmv_fee,
            net_cash_delta=-total_cost,
        )

    def _execute_cda_order_submission(
        self,
        tick: int,
        sheet: HouseholdBalanceSheet,
        payload: Stage2ActionPayload,
    ) -> ActionExecutionOutcome:
        if payload.asset not in self.exchange.books:
            return ActionExecutionOutcome(
                agent_id=sheet.agent_id,
                action_type=AgentActionType.PLACE_ORDER,
                accepted=False,
                reason="ASSET_BOOK_DISABLED",
            )
        book = self.exchange.get_book(payload.asset)
        qty = round(min(float(payload.quantity), self.cda_cfg.max_order_quantity), 6)
        side = payload.side
        if side is None or qty <= 1e-9:
            return ActionExecutionOutcome(
                agent_id=sheet.agent_id,
                action_type=AgentActionType.PLACE_ORDER,
                accepted=False,
                reason="INVALID_SIDE_OR_QUANTITY",
            )

        locked_cash = 0.0
        locked_asset = 0.0
        quantized_limit: Optional[float] = None

        if side == OrderSide.BID:
            spendable = round(sheet.liquid_cash - sheet.borrowing_limit_b_bar, 8)
            if payload.order_type == OrderType.LIMIT:
                if payload.limit_price is None or payload.limit_price <= 0.0:
                    return ActionExecutionOutcome(
                        agent_id=sheet.agent_id,
                        action_type=AgentActionType.PLACE_ORDER,
                        accepted=False,
                        reason="MISSING_LIMIT_PRICE",
                    )
                quantized_limit = book.quantize_price(payload.limit_price)
                req_cash = round(qty * quantized_limit, 8)
                if spendable + 1e-9 < req_cash:
                    return ActionExecutionOutcome(
                        agent_id=sheet.agent_id,
                        action_type=AgentActionType.PLACE_ORDER,
                        accepted=False,
                        reason=f"INSUFFICIENT_FUNDS_FOR_BID: need=${req_cash:.2f}, spendable=${spendable:.2f}",
                    )
                locked_cash = req_cash
            else:
                fillable, est_cost = book.estimate_market_sweep_cost(
                    OrderSide.BID, qty, exclude_agent_id=sheet.agent_id
                )
                if fillable <= 1e-9 or spendable <= 1e-9:
                    return ActionExecutionOutcome(
                        agent_id=sheet.agent_id,
                        action_type=AgentActionType.PLACE_ORDER,
                        accepted=False,
                        reason="NO_RESTING_ASK_LIQUIDITY_OR_ZERO_CASH",
                    )
                locked_cash = round(min(spendable, est_cost), 8)

            self.ledger.lock_cash_in_escrow(sheet.agent_id, locked_cash)
        else:
            if payload.order_type == OrderType.LIMIT:
                if payload.limit_price is None or payload.limit_price <= 0.0:
                    return ActionExecutionOutcome(
                        agent_id=sheet.agent_id,
                        action_type=AgentActionType.PLACE_ORDER,
                        accepted=False,
                        reason="MISSING_LIMIT_PRICE",
                    )
                quantized_limit = book.quantize_price(payload.limit_price)
            else:
                fillable, _ = book.estimate_market_sweep_cost(
                    OrderSide.ASK, qty, exclude_agent_id=sheet.agent_id
                )
                if fillable <= 1e-9:
                    return ActionExecutionOutcome(
                        agent_id=sheet.agent_id,
                        action_type=AgentActionType.PLACE_ORDER,
                        accepted=False,
                        reason="NO_RESTING_BID_LIQUIDITY",
                    )

            avail_inv = (
                sheet.consumable_inventory
                if payload.asset == AssetType.CONSUMABLE
                else sheet.illiquid_capital
            )
            if avail_inv + 1e-9 < qty:
                return ActionExecutionOutcome(
                    agent_id=sheet.agent_id,
                    action_type=AgentActionType.PLACE_ORDER,
                    accepted=False,
                    reason=f"INSUFFICIENT_INVENTORY_FOR_ASK: avail={avail_inv:.2f}, qty={qty:.2f}",
                )
            locked_asset = self.ledger.lock_asset_in_escrow(
                sheet.agent_id, payload.asset, qty
            )

        order = CDAOrder(
            order_id=f"ord_{tick:04d}_{uuid.uuid4().hex[:8]}",
            tick_submitted=tick,
            sequence_num=self.exchange.next_sequence_num(),
            agent_id=sheet.agent_id,
            asset=payload.asset,
            side=side,
            order_type=payload.order_type,
            limit_price=quantized_limit,
            quantity=qty,
        )

        res = self.exchange.submit_order(
            order=order,
            locked_cash=locked_cash,
            locked_asset=locked_asset,
            sales_tax_rate=self._effective_sales_tax_rate(),
        )

        net_cash_delta = 0.0
        affected_agents = {sheet.agent_id}

        for fill in res.fills:
            buyer_gross, seller_net = self.ledger.settle_trade_fill(fill)
            affected_agents.add(fill.buyer_id)
            affected_agents.add(fill.seller_id)

            if fill.asset == AssetType.CONSUMABLE:
                self.tick_consumable_spend[fill.buyer_id] = round(
                    self.tick_consumable_spend[fill.buyer_id] + buyer_gross, 8
                )

            if fill.buyer_id == sheet.agent_id:
                net_cash_delta -= buyer_gross
            if fill.seller_id == sheet.agent_id:
                net_cash_delta += seller_net

            self.tick_fills.append(fill)

        for buyer_id, refund_amt in res.price_improvement_refunds:
            self.ledger.release_cash_from_escrow(buyer_id, refund_amt)
            affected_agents.add(buyer_id)

        if res.unfilled_ioc_release is not None:
            self._apply_escrow_release(res.unfilled_ioc_release)

        # Recompute objective stress for ALL participants (taker AND resting makers, closes NEW-06c)
        for aid in affected_agents:
            self._refresh_stress(aid)

        self.audit_and_assert_sfc(tick)
        return ActionExecutionOutcome(
            agent_id=sheet.agent_id,
            action_type=AgentActionType.PLACE_ORDER,
            accepted=True,
            reason=f"CDA_{order.status.value}_FILLS={len(res.fills)}",
            submitted_order=order,
            fills=res.fills,
            net_cash_delta=round(net_cash_delta, 8),
        )

    # ========================================================================
    # 3. END-OF-TICK PHYSICS: EXPIRY, HARVEST, FLOWS, NEEDS, INSTITUTIONS & SFC
    # ========================================================================

    def step_end_of_tick_physics(self, tick: int) -> TickMacroSummary:
        # 1. Expire stale CDA orders past TTL and release escrow
        expired_releases = self.exchange.expire_all_stale_orders(tick)
        for rel in expired_releases:
            self._apply_escrow_release(rel)

        deaths_this_tick: List[str] = []
        obligation_defaults: List[str] = []
        interest_defaults: List[str] = []

        for aid, sheet in self.ledger.households.items():
            if not NeedsEngine.is_alive(sheet):
                continue

            health_mult = NeedsEngine.compute_productivity_multiplier(
                sheet, self.economy_cfg
            )

            # 2. Producer consumable harvest
            if sheet.base_consumable_production_q > 0.0:
                harvest = round(
                    sheet.base_consumable_production_q
                    * self.current_tfp_a_c
                    * health_mult,
                    6,
                )
                sheet.consumable_inventory = round(
                    sheet.consumable_inventory + harvest, 6
                )

            # 3A. Labor Wages (ProductionFirm -> Household)
            wage_shock_mult = max(
                0.25, 1.0 - 0.50 * sheet.shock_exposure_e * self.current_wage_shock_intensity
            )
            wage_due = round(sheet.base_wage * wage_shock_mult * health_mult, 8)
            wage_paid = self.ledger.transfer_firm_to_household(aid, wage_due)

            # 3B. Illiquid Capital Dividends (ProductionFirm -> Household)
            total_k = sheet.illiquid_capital + sheet.escrow_capital
            cap_div_due = TwoAssetAccounting.compute_capital_dividend_flow(
                total_k,
                self.economy_cfg,
                yield_multiplier=self.current_capital_yield_mult,
            )
            cap_div_paid = self.ledger.transfer_firm_to_household(aid, cap_div_due)

            # 3C. Liquid Interest / Borrowing Wedge (FinancialIntermediary <-> Household)
            int_due = TwoAssetAccounting.compute_liquid_interest_flow(
                sheet.liquid_cash,
                self.economy_cfg,
                credit_wedge_shock_addon=self.current_credit_wedge_addon,
            )
            int_paid, int_def = self.ledger.transfer_intermediary_interest(aid, int_due)
            if int_def:
                interest_defaults.append(aid)

            # 3D. Mandatory Periodic Obligation R_{i,t} (Household -> ProductionFirm)
            ob_paid, ob_def = self.ledger.transfer_household_to_firm_capped(
                aid, sheet.periodic_obligation_r
            )
            if ob_def:
                obligation_defaults.append(aid)

            self.tick_disposable_income[aid] = round(
                wage_paid + cap_div_paid + int_paid - ob_paid, 8
            )

            # 4. Biological Needs Engine (consume c_min, evolve health, handle economic death)
            met_out: MetabolicStepOutcome = NeedsEngine.step_metabolic_needs(
                sheet, self.economy_cfg
            )
            if met_out.died_this_tick:
                deaths_this_tick.append(aid)
                for d_rel in self.exchange.cancel_all_agent_orders(aid):
                    self._apply_escrow_release(d_rel)

        # 5. Execute Pluggable Institutions Stack
        inst_reports: Dict[str, Any] = {}
        tick_events = {
            "fills": list(self.tick_fills),
            "deaths": list(deaths_this_tick),
            "obligation_defaults": list(obligation_defaults),
        }
        for inst in self.institutions:
            rep = inst.step_end_of_tick(tick, self.ledger, tick_events)
            if rep:
                inst_reports[inst.plugin_name] = rep

        # 6. Snapshots, Prior-Tick Reference Tracking & KVW HtM Classification
        snapshots = self.exchange.get_all_snapshots(tick)
        c_snap = snapshots[AssetType.CONSUMABLE]
        k_snap = snapshots.get(AssetType.CAPITAL)
        prior_ref_for_this_tick = self.prior_tick_ref_price_consumable

        end_of_tick_ref = (
            c_snap.last_trade_price
            or c_snap.mid_price
            or self.prior_tick_ref_price_consumable
        )
        self.prior_tick_ref_price_consumable = round(float(end_of_tick_ref), 4)

        living_sheets = [
            h for h in self.ledger.households.values() if NeedsEngine.is_alive(h)
        ]
        n_living = len(living_sheets)
        p_htm = 0
        w_htm = 0
        non_htm = 0
        for h in living_sheets:
            cls_tag = TwoAssetAccounting.classify_htm_status(
                h, self.economy_cfg, end_of_tick_ref
            )
            if cls_tag == "POOR_HTM":
                p_htm += 1
            elif cls_tag == "WEALTHY_HTM":
                w_htm += 1
            else:
                non_htm += 1

        denom = max(1, n_living)
        c_fills_count = sum(
            1 for f in self.tick_fills if f.asset == AssetType.CONSUMABLE
        )

        # 7. Final Strict SFC & Escrow Parity Assertion
        sfc_audit = self.audit_and_assert_sfc(tick)

        return TickMacroSummary(
            tick=tick,
            shock_intensity_s=self.shock_intensity_s,
            living_agents_count=n_living,
            deaths_this_tick=deaths_this_tick,
            consumable_book=c_snap,
            capital_book=k_snap,
            prior_tick_ref_price_consumable=prior_ref_for_this_tick,
            fills_this_tick=list(self.tick_fills),
            consumable_market_frozen=(c_fills_count == 0),
            poor_htm_share=round(p_htm / denom, 4),
            wealthy_htm_share=round(w_htm / denom, 4),
            non_htm_share=round(non_htm / denom, 4),
            realized_consumable_spend_by_agent=dict(self.tick_consumable_spend),
            realized_disposable_income_by_agent=dict(self.tick_disposable_income),
            obligation_defaults_this_tick=obligation_defaults,
            interest_defaults_this_tick=interest_defaults,
            institution_reports=inst_reports,
            sfc_audit=sfc_audit,
        )
