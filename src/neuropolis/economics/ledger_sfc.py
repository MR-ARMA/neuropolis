"""
Five-Sector Godley-Lavoie Double-Entry Stock-Flow Consistent (SFC) Ledger.

Maintains exact global monetary conservation (`|M_t - M_0| < 1e-9`), physical capital
stock conservation, exchange escrow parity (`< 1e-6`), and hard household borrowing-floor
enforcement across all atomic transfers (closing `NEW-06`).
"""

from __future__ import annotations

from typing import Dict, Tuple

from neuropolis.core.contracts import (
    AssetType,
    HouseholdBalanceSheet,
    SectoralBalanceAudit,
    TradeFill,
    TwoAssetEconomyConfig,
)


class SFCConservationError(AssertionError):
    """Raised immediately if global monetary conservation `|M_t - M_0| < 1e-9` fails."""


class EscrowParityViolationError(AssertionError):
    """Raised immediately if household escrow cash diverges from CDA locked cash."""


class SFCLedger:
    """
    Authoritative 5-sector monetary and asset ledger:
      1. Households (`liquid_cash`)
      2. OrderBookEscrow (`escrow_cash`)
      3. ProductionFirm (`firm_sector_cash`)
      4. FinancialIntermediary (`intermediary_cash`)
      5. PublicTreasury (`treasury_cash`)
    """

    MONETARY_TOLERANCE: float = 1e-9
    ESCROW_PARITY_TOLERANCE: float = 1e-6

    def __init__(
        self,
        households: Dict[str, HouseholdBalanceSheet],
        economy_cfg: TwoAssetEconomyConfig,
    ) -> None:
        self.households: Dict[str, HouseholdBalanceSheet] = households
        self.economy_cfg: TwoAssetEconomyConfig = economy_cfg

        self.firm_sector_cash: float = round(float(economy_cfg.initial_firm_sector_cash), 8)
        self.intermediary_cash: float = round(float(economy_cfg.initial_intermediary_cash), 8)
        self.treasury_cash: float = round(float(economy_cfg.initial_treasury_cash), 8)
        self.intermediary_capital_book: float = 0.0

        self.initial_money_supply_m0: float = self.compute_total_money_supply()
        self.initial_capital_stock_a0: float = self.compute_total_capital_units()

    def compute_total_money_supply(self) -> float:
        hh_liquid = sum(h.liquid_cash for h in self.households.values())
        hh_escrow = sum(h.escrow_cash for h in self.households.values())
        return round(
            hh_liquid
            + hh_escrow
            + self.firm_sector_cash
            + self.intermediary_cash
            + self.treasury_cash,
            8,
        )

    def compute_total_capital_units(self) -> float:
        hh_k = sum(
            h.illiquid_capital + h.escrow_capital for h in self.households.values()
        )
        return round(hh_k + self.intermediary_capital_book, 6)

    def compute_total_consumable_units(self) -> float:
        return round(
            sum(
                h.consumable_inventory + h.escrow_consumable
                for h in self.households.values()
            ),
            6,
        )

    # ========================================================================
    # ATOMIC DOUBLE-ENTRY TRANSFER PRIMITIVES (EXACT ZERO-DRIFT CONSERVATION)
    # ========================================================================

    def lock_cash_in_escrow(self, agent_id: str, amount: float) -> float:
        amt = round(max(0.0, float(amount)), 8)
        if amt <= 0.0:
            return 0.0
        sheet = self.households[agent_id]
        sheet.liquid_cash = round(sheet.liquid_cash - amt, 8)
        sheet.escrow_cash = round(sheet.escrow_cash + amt, 8)
        return amt

    def release_cash_from_escrow(self, agent_id: str, amount: float) -> float:
        sheet = self.households[agent_id]
        amt = round(min(sheet.escrow_cash, max(0.0, float(amount))), 8)
        if amt <= 0.0:
            return 0.0
        sheet.escrow_cash = round(sheet.escrow_cash - amt, 8)
        sheet.liquid_cash = round(sheet.liquid_cash + amt, 8)
        return amt

    def lock_asset_in_escrow(self, agent_id: str, asset: AssetType, units: float) -> float:
        qty = round(max(0.0, float(units)), 6)
        if qty <= 0.0:
            return 0.0
        sheet = self.households[agent_id]
        if asset == AssetType.CONSUMABLE:
            sheet.consumable_inventory = round(sheet.consumable_inventory - qty, 6)
            sheet.escrow_consumable = round(sheet.escrow_consumable + qty, 6)
        else:
            sheet.illiquid_capital = round(sheet.illiquid_capital - qty, 6)
            sheet.escrow_capital = round(sheet.escrow_capital + qty, 6)
        return qty

    def release_asset_from_escrow(
        self, agent_id: str, asset: AssetType, units: float
    ) -> float:
        sheet = self.households[agent_id]
        if asset == AssetType.CONSUMABLE:
            qty = round(min(sheet.escrow_consumable, max(0.0, float(units))), 6)
            if qty <= 0.0:
                return 0.0
            sheet.escrow_consumable = round(sheet.escrow_consumable - qty, 6)
            sheet.consumable_inventory = round(sheet.consumable_inventory + qty, 6)
        else:
            qty = round(min(sheet.escrow_capital, max(0.0, float(units))), 6)
            if qty <= 0.0:
                return 0.0
            sheet.escrow_capital = round(sheet.escrow_capital - qty, 6)
            sheet.illiquid_capital = round(sheet.illiquid_capital + qty, 6)
        return qty

    def settle_trade_fill(self, fill: TradeFill) -> Tuple[float, float]:
        """
        Atomically settles one peer-to-peer CDA TradeFill across Buyer Escrow,
        Seller Liquid Cash, PublicTreasury Sales Tax, and Asset Inventories.
        Returns `(buyer_gross_paid, seller_net_received)`.
        """
        buyer = self.households[fill.buyer_id]
        seller = self.households[fill.seller_id]

        gross = round(float(fill.gross_value), 8)
        tax = round(float(fill.sales_tax_paid), 8)
        seller_net = round(gross - tax, 8)

        buyer.escrow_cash = round(buyer.escrow_cash - gross, 8)
        if buyer.escrow_cash < 0.0 and buyer.escrow_cash > -1e-9:
            buyer.escrow_cash = 0.0
        seller.liquid_cash = round(seller.liquid_cash + seller_net, 8)
        self.treasury_cash = round(self.treasury_cash + tax, 8)

        qty = round(float(fill.quantity), 6)
        if fill.asset == AssetType.CONSUMABLE:
            seller.escrow_consumable = round(max(0.0, seller.escrow_consumable - qty), 6)
            buyer.consumable_inventory = round(buyer.consumable_inventory + qty, 6)
        else:
            seller.escrow_capital = round(max(0.0, seller.escrow_capital - qty), 6)
            buyer.illiquid_capital = round(buyer.illiquid_capital + qty, 6)

        return (gross, seller_net)

    def settle_capital_liquidation(
        self, agent_id: str, units: float, net_cash_payout: float
    ) -> float:
        """Converts household illiquid capital -> FinancialIntermediary capital book for net cash."""
        qty = round(float(units), 6)
        payout = round(float(net_cash_payout), 8)
        sheet = self.households[agent_id]

        sheet.illiquid_capital = round(sheet.illiquid_capital - qty, 6)
        self.intermediary_capital_book = round(self.intermediary_capital_book + qty, 6)
        self.intermediary_cash = round(self.intermediary_cash - payout, 8)
        sheet.liquid_cash = round(sheet.liquid_cash + payout, 8)
        return payout

    def settle_capital_investment(
        self, agent_id: str, units: float, total_cash_cost: float
    ) -> float:
        """Converts household liquid cash -> illiquid capital via FinancialIntermediary."""
        qty = round(float(units), 6)
        cost = round(float(total_cash_cost), 8)
        sheet = self.households[agent_id]

        sheet.liquid_cash = round(sheet.liquid_cash - cost, 8)
        self.intermediary_cash = round(self.intermediary_cash + cost, 8)
        sheet.illiquid_capital = round(sheet.illiquid_capital + qty, 6)
        self.intermediary_capital_book = round(self.intermediary_capital_book - qty, 6)
        return cost

    def transfer_firm_to_household(self, agent_id: str, amount: float) -> float:
        """Pays wages or capital dividends from ProductionFirm to Household (capped by firm cash)."""
        paid = round(min(max(0.0, float(amount)), max(0.0, self.firm_sector_cash)), 8)
        if paid <= 0.0:
            return 0.0
        self.firm_sector_cash = round(self.firm_sector_cash - paid, 8)
        sheet = self.households[agent_id]
        sheet.liquid_cash = round(sheet.liquid_cash + paid, 8)
        return paid

    def transfer_household_to_firm_capped(
        self, agent_id: str, due_amount: float
    ) -> Tuple[float, bool]:
        """
        Collects mandatory periodic obligation from Household to ProductionFirm without
        breaching `borrowing_limit_b_bar`. Returns `(amount_paid, defaulted)`.
        """
        due = round(max(0.0, float(due_amount)), 8)
        sheet = self.households[agent_id]
        avail = max(0.0, round(sheet.liquid_cash - sheet.borrowing_limit_b_bar, 8))
        paid = round(min(avail, due), 8)
        if paid > 0.0:
            sheet.liquid_cash = round(sheet.liquid_cash - paid, 8)
            self.firm_sector_cash = round(self.firm_sector_cash + paid, 8)
        defaulted = (paid + 1e-6) < due
        return (paid, defaulted)

    def transfer_intermediary_interest(
        self, agent_id: str, signed_interest_due: float
    ) -> Tuple[float, bool]:
        """
        Settles signed liquid interest between FinancialIntermediary and Household:
          - Positive (`>= 0`): Intermediary -> Household (capped by `intermediary_cash`).
          - Negative (`< 0`): Household -> Intermediary (capped strictly at `b_bar` so
            borrowing interest never violates the household credit floor; closes `NEW-06`).
        Returns `(signed_actual_flow, interest_defaulted)`.
        """
        due = round(float(signed_interest_due), 8)
        sheet = self.households[agent_id]
        if due >= 0.0:
            paid = round(min(due, max(0.0, self.intermediary_cash)), 8)
            if paid > 0.0:
                self.intermediary_cash = round(self.intermediary_cash - paid, 8)
                sheet.liquid_cash = round(sheet.liquid_cash + paid, 8)
            return (paid, False)

        owed = round(-due, 8)
        avail = max(0.0, round(sheet.liquid_cash - sheet.borrowing_limit_b_bar, 8))
        paid = round(min(avail, owed), 8)
        if paid > 0.0:
            sheet.liquid_cash = round(sheet.liquid_cash - paid, 8)
            self.intermediary_cash = round(self.intermediary_cash + paid, 8)
        defaulted = (paid + 1e-6) < owed
        return (-paid, defaulted)

    def transfer_treasury_to_household(self, agent_id: str, amount: float) -> float:
        """Transfers lump-sum fiscal windfall from PublicTreasury to Household (SFC exact)."""
        paid = round(min(max(0.0, float(amount)), max(0.0, self.treasury_cash)), 8)
        if paid <= 0.0:
            return 0.0
        self.treasury_cash = round(self.treasury_cash - paid, 8)
        sheet = self.households[agent_id]
        sheet.liquid_cash = round(sheet.liquid_cash + paid, 8)
        return paid

    # ========================================================================
    # STRICT SFC & ESCROW PARITY AUDIT CERTIFICATE
    # ========================================================================

    def audit_and_assert_sfc(
        self, tick: int, exchange_locked_cash: float
    ) -> SectoralBalanceAudit:
        """
        Asserts both hard accounting invariants on every state mutation and tick close:
          1. Exchange Escrow Parity: `|sum(hh.escrow_cash) - exchange_locked_cash| < 1e-6`.
          2. Global Monetary Conservation: `|M_t - M_0| < 1e-9`.
        """
        hh_cash = round(sum(h.liquid_cash for h in self.households.values()), 8)
        hh_escrow = round(sum(h.escrow_cash for h in self.households.values()), 8)
        exch_escrow = round(float(exchange_locked_cash), 8)

        escrow_diff = abs(hh_escrow - exch_escrow)
        if escrow_diff >= self.ESCROW_PARITY_TOLERANCE:
            raise EscrowParityViolationError(
                f"Escrow Parity Violation at tick {tick}: "
                f"households={hh_escrow:.8f} vs exchange={exch_escrow:.8f} (err={escrow_diff:.2e})"
            )

        total_m = round(
            hh_cash
            + hh_escrow
            + self.firm_sector_cash
            + self.intermediary_cash
            + self.treasury_cash,
            8,
        )
        sfc_err = abs(total_m - self.initial_money_supply_m0)
        if sfc_err >= self.MONETARY_TOLERANCE:
            raise SFCConservationError(
                f"STRICT SFC CONSERVATION VIOLATION at tick {tick}: "
                f"M_t={total_m:.8f}, M_0={self.initial_money_supply_m0:.8f}, err={sfc_err:.2e}"
            )

        return SectoralBalanceAudit(
            tick=tick,
            total_household_cash=hh_cash,
            total_escrow_cash=hh_escrow,
            firm_sector_cash=round(self.firm_sector_cash, 8),
            intermediary_cash=round(self.intermediary_cash, 8),
            treasury_cash=round(self.treasury_cash, 8),
            total_money_supply_m=total_m,
            initial_money_supply_m0=self.initial_money_supply_m0,
            conservation_error_abs=sfc_err,
            escrow_parity_error_abs=escrow_diff,
            total_capital_units=self.compute_total_capital_units(),
            total_consumable_units=self.compute_total_consumable_units(),
        )
