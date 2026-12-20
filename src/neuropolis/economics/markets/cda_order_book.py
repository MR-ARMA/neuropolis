"""
Pure Price-Time Priority Continuous Double Auction (CDA) Order Book Plugin.

Guarantees:
  - Bids sorted by `(-limit_price, sequence_num)`; Asks by `(+limit_price, sequence_num)`.
  - Strict crossing (`Bid >= Ask` for LIMIT; IOC book sweep for MARKET) with maker-price fills.
  - Self-trade prevention skipping resting orders from the submitting agent.
  - Floor-quantized `MARKET BID` sweeps preventing `1e-6` rounding-dust escrow underflow (`NEW-06`).
  - Explicit `prior_close_price` tracking supporting cold-start anchoring (`BUG-03`) and
    prior-tick KKT markup evaluation (`BUG-06`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Tuple
import uuid

from neuropolis.core.contracts import (
    AssetType,
    CDAMarketConfig,
    CDAOrder,
    OrderBookSnapshot,
    OrderSide,
    OrderStatus,
    OrderType,
    PriceLevelDepth,
    TradeFill,
)
from neuropolis.core.registry import PluginNamespace, register_plugin


@dataclass
class OrderEscrowRelease:
    """Exact collateral returned to an agent on cancellation, TTL expiry, or unfilled IOC."""

    order_id: str
    agent_id: str
    asset: AssetType
    side: OrderSide
    cash_to_release: float = 0.0
    asset_units_to_release: float = 0.0


@dataclass
class OrderSubmissionResult:
    """Atomic matching outcome returned by the CDA exchange to `GameMaster`."""

    order: CDAOrder
    fills: List[TradeFill]
    price_improvement_refunds: List[Tuple[str, float]]
    unfilled_ioc_release: Optional[OrderEscrowRelease] = None


class AssetOrderBook:
    """Single-asset Price-Time Priority Limit Order Book with exact escrow accounting."""

    def __init__(
        self,
        asset: AssetType,
        config: CDAMarketConfig,
        prior_close_price: Optional[float] = None,
    ) -> None:
        self.asset = asset
        self.config = config
        self.bids: List[CDAOrder] = []
        self.asks: List[CDAOrder] = []
        self.orders_by_id: Dict[str, CDAOrder] = {}
        self.locked_cash_by_order: Dict[str, float] = {}
        self.locked_asset_by_order: Dict[str, float] = {}

        default_prior = (
            config.prior_close_consumable
            if asset == AssetType.CONSUMABLE
            else config.prior_close_capital
        )
        self.prior_close_price: float = float(
            prior_close_price if prior_close_price is not None else default_prior
        )
        self.last_trade_price: Optional[float] = None
        self.tick_volume: float = 0.0
        self.current_tick_tracker: int = -1

    def quantize_price(self, raw_price: float) -> float:
        clipped = max(
            self.config.min_order_price,
            min(self.config.max_order_price, float(raw_price)),
        )
        steps = round(clipped / self.config.tick_size)
        return round(max(self.config.min_order_price, steps * self.config.tick_size), 4)

    def _sort_books(self) -> None:
        self.bids.sort(key=lambda o: (-(o.limit_price or 0.0), o.sequence_num))
        self.asks.sort(key=lambda o: ((o.limit_price or 1e9), o.sequence_num))

    def _roll_tick_if_needed(self, tick: int) -> None:
        if tick != self.current_tick_tracker:
            if self.current_tick_tracker >= 0:
                ref = self.last_trade_price
                if ref is None:
                    bb = self.best_bid()
                    ba = self.best_ask()
                    if bb is not None and ba is not None:
                        ref = round(0.5 * (bb + ba), 4)
                if ref is not None:
                    self.prior_close_price = ref
            self.current_tick_tracker = tick
            self.tick_volume = 0.0

    def best_bid(self) -> Optional[float]:
        self._sort_books()
        return self.bids[0].limit_price if self.bids else None

    def best_ask(self) -> Optional[float]:
        self._sort_books()
        return self.asks[0].limit_price if self.asks else None

    def estimate_market_sweep_cost(
        self, side: OrderSide, quantity: float, exclude_agent_id: str
    ) -> Tuple[float, float]:
        """Estimates fillable quantity and exact gross cash required to sweep resting liquidity."""
        self._sort_books()
        resting_book = self.asks if side == OrderSide.BID else self.bids
        rem = float(quantity)
        fillable = 0.0
        gross_cash = 0.0
        for resting in resting_book:
            if rem <= 1e-9:
                break
            if resting.agent_id == exclude_agent_id:
                continue
            avail = resting.remaining_quantity
            if avail <= 1e-9 or resting.limit_price is None:
                continue
            take = min(rem, avail)
            fillable += take
            gross_cash += take * resting.limit_price
            rem -= take
        return (round(fillable, 6), round(gross_cash, 8))

    def submit_order(
        self,
        order: CDAOrder,
        locked_cash: float,
        locked_asset: float,
        sales_tax_rate: float,
    ) -> OrderSubmissionResult:
        """
        Matches incoming LIMIT or MARKET orders against the opposite resting book.
        Enforces floor-safe `MARKET BID` quantity sizing so `gross_val <= avail_bid_cash`
        is mathematically guaranteed on every fill (`NEW-06` closure).
        """
        self._roll_tick_if_needed(order.tick_submitted)

        if order.order_type == OrderType.LIMIT and order.limit_price is not None:
            order.limit_price = self.quantize_price(order.limit_price)

        self.orders_by_id[order.order_id] = order
        self.locked_cash_by_order[order.order_id] = round(float(locked_cash), 8)
        self.locked_asset_by_order[order.order_id] = round(float(locked_asset), 8)

        self._sort_books()
        fills: List[TradeFill] = []
        price_improvement_refunds: List[Tuple[str, float]] = []

        if order.side == OrderSide.BID:
            opposite_book = self.asks
            idx = 0
            while order.remaining_quantity > 1e-9 and idx < len(opposite_book):
                resting_ask = opposite_book[idx]
                if resting_ask.agent_id == order.agent_id:
                    idx += 1
                    continue
                ask_price = resting_ask.limit_price
                if ask_price is None:
                    idx += 1
                    continue

                if order.order_type == OrderType.LIMIT and (
                    order.limit_price is None or order.limit_price + 1e-9 < ask_price
                ):
                    break

                avail_bid_cash = self.locked_cash_by_order[order.order_id]
                if order.order_type == OrderType.MARKET:
                    max_aff = math.floor((avail_bid_cash / ask_price) * 1_000_000.0) / 1_000_000.0
                    raw_take = min(
                        order.remaining_quantity,
                        resting_ask.remaining_quantity,
                        max_aff,
                    )
                    fill_qty = math.floor(raw_take * 1_000_000.0 + 1e-9) / 1_000_000.0
                else:
                    fill_qty = round(
                        min(order.remaining_quantity, resting_ask.remaining_quantity),
                        6,
                    )

                if fill_qty <= 1e-9:
                    break

                exec_price = ask_price
                gross_val = round(fill_qty * exec_price, 8)
                while gross_val > avail_bid_cash + 1e-12 and fill_qty > 1e-6:
                    fill_qty = round(fill_qty - 1e-6, 6)
                    gross_val = round(fill_qty * exec_price, 8)
                if fill_qty <= 1e-9 or gross_val <= 1e-12 or gross_val > avail_bid_cash + 1e-12:
                    break

                tax_paid = round(gross_val * sales_tax_rate, 8)

                order.filled_quantity = round(order.filled_quantity + fill_qty, 6)
                resting_ask.filled_quantity = round(
                    resting_ask.filled_quantity + fill_qty, 6
                )
                order.status = (
                    OrderStatus.FILLED
                    if order.remaining_quantity <= 1e-9
                    else OrderStatus.PARTIALLY_FILLED
                )
                resting_ask.status = (
                    OrderStatus.FILLED
                    if resting_ask.remaining_quantity <= 1e-9
                    else OrderStatus.PARTIALLY_FILLED
                )

                if order.order_type == OrderType.LIMIT and order.limit_price is not None:
                    if order.remaining_quantity <= 1e-9:
                        escrow_consumed = avail_bid_cash
                    else:
                        escrow_consumed = min(
                            avail_bid_cash, round(fill_qty * order.limit_price, 8)
                        )
                    gross_val = min(gross_val, escrow_consumed)
                    tax_paid = round(gross_val * sales_tax_rate, 8)
                    refund = round(max(0.0, escrow_consumed - gross_val), 8)
                    self.locked_cash_by_order[order.order_id] = round(
                        max(0.0, avail_bid_cash - escrow_consumed), 8
                    )
                    if refund > 1e-9:
                        price_improvement_refunds.append((order.agent_id, refund))
                else:
                    self.locked_cash_by_order[order.order_id] = round(
                        max(0.0, avail_bid_cash - gross_val), 8
                    )

                self.locked_asset_by_order[resting_ask.order_id] = round(
                    max(0.0, self.locked_asset_by_order[resting_ask.order_id] - fill_qty),
                    8,
                )

                fills.append(
                    TradeFill(
                        fill_id=f"fill_{order.tick_submitted:04d}_{uuid.uuid4().hex[:8]}",
                        tick=order.tick_submitted,
                        asset=self.asset,
                        buy_order_id=order.order_id,
                        sell_order_id=resting_ask.order_id,
                        buyer_id=order.agent_id,
                        seller_id=resting_ask.agent_id,
                        execution_price=exec_price,
                        quantity=fill_qty,
                        gross_value=gross_val,
                        sales_tax_paid=tax_paid,
                        maker_side=OrderSide.ASK,
                    )
                )
                self.last_trade_price = exec_price
                self.tick_volume = round(self.tick_volume + fill_qty, 6)

                if resting_ask.remaining_quantity <= 1e-9:
                    opposite_book.pop(idx)
                else:
                    idx += 1
        else:
            opposite_book = self.bids
            idx = 0
            while order.remaining_quantity > 1e-9 and idx < len(opposite_book):
                resting_bid = opposite_book[idx]
                if resting_bid.agent_id == order.agent_id:
                    idx += 1
                    continue
                bid_price = resting_bid.limit_price
                if bid_price is None:
                    idx += 1
                    continue

                if order.order_type == OrderType.LIMIT and (
                    order.limit_price is None or bid_price + 1e-9 < order.limit_price
                ):
                    break

                avail_resting_cash = self.locked_cash_by_order[resting_bid.order_id]
                fill_qty = round(
                    min(order.remaining_quantity, resting_bid.remaining_quantity), 6
                )
                if fill_qty <= 1e-9:
                    break

                exec_price = bid_price
                gross_val = round(fill_qty * exec_price, 8)
                if resting_bid.remaining_quantity - fill_qty <= 1e-9:
                    gross_val = min(gross_val, avail_resting_cash)
                else:
                    gross_val = min(gross_val, avail_resting_cash)
                if gross_val <= 1e-12:
                    break

                tax_paid = round(gross_val * sales_tax_rate, 8)

                order.filled_quantity = round(order.filled_quantity + fill_qty, 6)
                resting_bid.filled_quantity = round(
                    resting_bid.filled_quantity + fill_qty, 6
                )
                order.status = (
                    OrderStatus.FILLED
                    if order.remaining_quantity <= 1e-9
                    else OrderStatus.PARTIALLY_FILLED
                )
                resting_bid.status = (
                    OrderStatus.FILLED
                    if resting_bid.remaining_quantity <= 1e-9
                    else OrderStatus.PARTIALLY_FILLED
                )

                self.locked_cash_by_order[resting_bid.order_id] = round(
                    max(0.0, avail_resting_cash - gross_val), 8
                )
                self.locked_asset_by_order[order.order_id] = round(
                    max(0.0, self.locked_asset_by_order[order.order_id] - fill_qty), 8
                )

                # Release any sub-cent rounding dust on a fully filled resting bid
                if resting_bid.remaining_quantity <= 1e-9:
                    bid_dust = self.locked_cash_by_order.pop(resting_bid.order_id, 0.0)
                    if bid_dust > 1e-9:
                        price_improvement_refunds.append((resting_bid.agent_id, bid_dust))

                fills.append(
                    TradeFill(
                        fill_id=f"fill_{order.tick_submitted:04d}_{uuid.uuid4().hex[:8]}",
                        tick=order.tick_submitted,
                        asset=self.asset,
                        buy_order_id=resting_bid.order_id,
                        sell_order_id=order.order_id,
                        buyer_id=resting_bid.agent_id,
                        seller_id=order.agent_id,
                        execution_price=exec_price,
                        quantity=fill_qty,
                        gross_value=gross_val,
                        sales_tax_paid=tax_paid,
                        maker_side=OrderSide.BID,
                    )
                )
                self.last_trade_price = exec_price
                self.tick_volume = round(self.tick_volume + fill_qty, 6)

                if resting_bid.remaining_quantity <= 1e-9:
                    opposite_book.pop(idx)
                else:
                    idx += 1

        unfilled_release: Optional[OrderEscrowRelease] = None
        if order.remaining_quantity > 1e-9:
            if order.order_type == OrderType.LIMIT:
                if order.side == OrderSide.BID:
                    self.bids.append(order)
                else:
                    self.asks.append(order)
                self._sort_books()
            else:
                rem_cash = self.locked_cash_by_order.pop(order.order_id, 0.0)
                rem_asset = self.locked_asset_by_order.pop(order.order_id, 0.0)
                if order.filled_quantity <= 1e-9:
                    order.status = OrderStatus.CANCELLED
                unfilled_release = OrderEscrowRelease(
                    order_id=order.order_id,
                    agent_id=order.agent_id,
                    asset=self.asset,
                    side=order.side,
                    cash_to_release=rem_cash,
                    asset_units_to_release=rem_asset,
                )
        else:
            rem_cash = self.locked_cash_by_order.pop(order.order_id, 0.0)
            rem_asset = self.locked_asset_by_order.pop(order.order_id, 0.0)
            if rem_cash > 1e-9 or rem_asset > 1e-9:
                unfilled_release = OrderEscrowRelease(
                    order_id=order.order_id,
                    agent_id=order.agent_id,
                    asset=self.asset,
                    side=order.side,
                    cash_to_release=rem_cash,
                    asset_units_to_release=rem_asset,
                )

        return OrderSubmissionResult(
            order=order,
            fills=fills,
            price_improvement_refunds=price_improvement_refunds,
            unfilled_ioc_release=unfilled_release,
        )

    def cancel_order(
        self, order_id: str, requesting_agent_id: Optional[str] = None
    ) -> Optional[OrderEscrowRelease]:
        order = self.orders_by_id.get(order_id)
        if order is None:
            return None
        if requesting_agent_id is not None and order.agent_id != requesting_agent_id:
            return None
        if order.status not in (OrderStatus.OPEN, OrderStatus.PARTIALLY_FILLED):
            return None

        if order.side == OrderSide.BID:
            self.bids = [o for o in self.bids if o.order_id != order_id]
        else:
            self.asks = [o for o in self.asks if o.order_id != order_id]

        order.status = OrderStatus.CANCELLED
        rem_cash = self.locked_cash_by_order.pop(order_id, 0.0)
        rem_asset = self.locked_asset_by_order.pop(order_id, 0.0)
        return OrderEscrowRelease(
            order_id=order_id,
            agent_id=order.agent_id,
            asset=self.asset,
            side=order.side,
            cash_to_release=rem_cash,
            asset_units_to_release=rem_asset,
        )

    def cancel_all_agent_orders(self, agent_id: str) -> List[OrderEscrowRelease]:
        open_ids = [o.order_id for o in (self.bids + self.asks) if o.agent_id == agent_id]
        releases: List[OrderEscrowRelease] = []
        for oid in open_ids:
            rel = self.cancel_order(oid, requesting_agent_id=agent_id)
            if rel is not None:
                releases.append(rel)
        return releases

    def expire_stale_orders(self, current_tick: int) -> List[OrderEscrowRelease]:
        ttl = self.config.order_ttl_ticks
        stale_ids = [
            o.order_id
            for o in (self.bids + self.asks)
            if (current_tick - o.tick_submitted) >= ttl
        ]
        releases: List[OrderEscrowRelease] = []
        for oid in stale_ids:
            rel = self.cancel_order(oid)
            if rel is not None:
                releases.append(rel)
        return releases

    def total_locked_cash(self) -> float:
        return round(sum(self.locked_cash_by_order.values()), 8)

    def total_locked_asset(self) -> float:
        return round(sum(self.locked_asset_by_order.values()), 8)

    def get_open_orders_for_agent(self, agent_id: str) -> List[CDAOrder]:
        return [o for o in (self.bids + self.asks) if o.agent_id == agent_id]

    def get_snapshot(self, tick: int) -> OrderBookSnapshot:
        self._sort_books()
        bb = self.bids[0].limit_price if self.bids else None
        ba = self.asks[0].limit_price if self.asks else None
        mid = round(0.5 * (bb + ba), 4) if (bb is not None and ba is not None) else None
        spread = round(ba - bb, 4) if (bb is not None and ba is not None) else None

        def _aggregate_top5(orders: List[CDAOrder]) -> List[PriceLevelDepth]:
            levels: Dict[float, Tuple[float, int]] = {}
            for o in orders:
                if o.limit_price is None or o.remaining_quantity <= 1e-9:
                    continue
                qty, cnt = levels.get(o.limit_price, (0.0, 0))
                levels[o.limit_price] = (round(qty + o.remaining_quantity, 6), cnt + 1)
            return [
                PriceLevelDepth(price=p, total_quantity=q, order_count=c)
                for p, (q, c) in list(levels.items())[:5]
            ]

        tick_vol = self.tick_volume if tick == self.current_tick_tracker else 0.0
        return OrderBookSnapshot(
            tick=tick,
            asset=self.asset,
            best_bid=bb,
            best_ask=ba,
            mid_price=mid,
            spread=spread,
            last_trade_price=self.last_trade_price,
            prior_close_price=self.prior_close_price,
            tick_volume=tick_vol,
            bids_top5=_aggregate_top5(self.bids),
            asks_top5=_aggregate_top5(self.asks),
        )


@register_plugin(PluginNamespace.MARKETS, "cda_order_book")
class ContinuousDoubleAuctionExchange:
    """
    Multi-asset Price-Time Priority Continuous Double Auction Exchange plugin
    implementing `IMarketEngine`.
    """

    plugin_name: str = "cda_order_book"
    plugin_version: str = "3.0.0"

    def __init__(
        self,
        config: Optional[CDAMarketConfig] = None,
        **params: Any,
    ) -> None:
        self.config: CDAMarketConfig = (
            config if config is not None else CDAMarketConfig(**params)
        )
        self.sequence_counter: int = 0
        self.books: Dict[AssetType, AssetOrderBook] = {
            AssetType.CONSUMABLE: AssetOrderBook(
                AssetType.CONSUMABLE,
                self.config,
                prior_close_price=self.config.prior_close_consumable,
            ),
        }
        if self.config.enable_capital_secondary_book:
            self.books[AssetType.CAPITAL] = AssetOrderBook(
                AssetType.CAPITAL,
                self.config,
                prior_close_price=self.config.prior_close_capital,
            )

    def next_sequence_num(self) -> int:
        self.sequence_counter += 1
        return self.sequence_counter

    def get_book(self, asset: AssetType) -> AssetOrderBook:
        if asset not in self.books:
            raise ValueError(f"CDA order book is not enabled for asset {asset.value}.")
        return self.books[asset]

    def submit_order(
        self,
        order: CDAOrder,
        locked_cash: float,
        locked_asset: float,
        sales_tax_rate: float,
    ) -> OrderSubmissionResult:
        return self.get_book(order.asset).submit_order(
            order=order,
            locked_cash=locked_cash,
            locked_asset=locked_asset,
            sales_tax_rate=sales_tax_rate,
        )

    def cancel_order(
        self, order_id: str, requesting_agent_id: Optional[str] = None
    ) -> Optional[OrderEscrowRelease]:
        for book in self.books.values():
            rel = book.cancel_order(order_id, requesting_agent_id=requesting_agent_id)
            if rel is not None:
                return rel
        return None

    def cancel_all_agent_orders(self, agent_id: str) -> List[OrderEscrowRelease]:
        all_releases: List[OrderEscrowRelease] = []
        for book in self.books.values():
            all_releases.extend(book.cancel_all_agent_orders(agent_id))
        return all_releases

    def expire_all_stale_orders(self, current_tick: int) -> List[OrderEscrowRelease]:
        all_releases: List[OrderEscrowRelease] = []
        for book in self.books.values():
            all_releases.extend(book.expire_stale_orders(current_tick))
        return all_releases

    def total_exchange_locked_cash(self) -> float:
        return round(sum(b.total_locked_cash() for b in self.books.values()), 8)

    def get_open_orders_for_agent(self, agent_id: str) -> List[CDAOrder]:
        open_orders: List[CDAOrder] = []
        for book in self.books.values():
            open_orders.extend(book.get_open_orders_for_agent(agent_id))
        return open_orders

    def get_all_snapshots(self, tick: int) -> Dict[AssetType, OrderBookSnapshot]:
        return {asset: book.get_snapshot(tick) for asset, book in self.books.items()}

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "assets": [a.value for a in self.books],
            "tick_size": self.config.tick_size,
            "order_ttl_ticks": self.config.order_ttl_ticks,
        }
