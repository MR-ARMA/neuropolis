"""
Two-Asset Portfolio & Convex Adjustment Cost Mathematics.

Implements Kaplan, Violante, & Weidner (2014) [VERIFY] Hand-to-Mouth classification
(1-paycheck cutoff closing `BUG-07`) and Kaplan, Moll, & Violante (2018) [VERIFY]
convex capital liquidation/adjustment costs `chi(d, a)`.
"""

from __future__ import annotations

from typing import Literal, Optional

from neuropolis.core.contracts import HouseholdBalanceSheet, TwoAssetEconomyConfig


class TwoAssetAccounting:
    """Pure static portfolio accounting functions for the Two-Asset SFC household model."""

    @staticmethod
    def compute_kmv_adjustment_cost_cash(
        delta_capital_units: float,
        current_capital_units: float,
        cfg: TwoAssetEconomyConfig,
    ) -> float:
        r"""
        Kaplan-Moll-Violante convex adjustment cost in currency units:
          \chi_units(d, a) = \chi_0 |d| + [\chi_1 / (1 + \chi_2)] * (|d| / a_tilde)^(1 + \chi_2) * a_tilde
        Capped strictly below 85% of gross par value so liquidation always yields positive cash.
        """
        abs_d = abs(float(delta_capital_units))
        if abs_d <= 1e-9:
            return 0.0

        a_denom = max(float(current_capital_units), cfg.kmv_a_min)
        chi_units = cfg.kmv_chi_0 * abs_d + (
            cfg.kmv_chi_1 / (1.0 + cfg.kmv_chi_2)
        ) * ((abs_d / a_denom) ** (1.0 + cfg.kmv_chi_2)) * a_denom

        gross_par = abs_d * cfg.capital_unit_par_value
        raw_cash_fee = chi_units * cfg.capital_unit_par_value
        capped_fee = min(raw_cash_fee, 0.85 * gross_par)
        return round(float(capped_fee), 8)

    @staticmethod
    def compute_liquid_interest_flow(
        liquid_cash: float,
        cfg: TwoAssetEconomyConfig,
        credit_wedge_shock_addon: float = 0.0,
    ) -> float:
        """Signed per-tick liquid return (`+` on positive cash, `-` with borrowing wedge)."""
        b = float(liquid_cash)
        if b >= 0.0:
            return round(b * cfg.liquid_return_rate_rb, 8)
        borrowing_rate = (
            cfg.liquid_return_rate_rb
            + cfg.borrowing_wedge_kappa
            + max(0.0, float(credit_wedge_shock_addon))
        )
        return round(b * borrowing_rate, 8)

    @staticmethod
    def compute_capital_dividend_flow(
        total_capital_units: float,
        cfg: TwoAssetEconomyConfig,
        yield_multiplier: float = 1.0,
    ) -> float:
        """Per-tick productive dividend paid on total household capital (available + escrow)."""
        a = max(0.0, float(total_capital_units))
        if a <= 1e-9:
            return 0.0
        eff_rk = cfg.capital_return_rate_rk * max(0.0, float(yield_multiplier))
        return round(a * cfg.capital_unit_par_value * eff_rk, 8)

    @staticmethod
    def classify_htm_status(
        sheet: HouseholdBalanceSheet,
        cfg: TwoAssetEconomyConfig,
        consumable_market_price: float,
    ) -> Literal["POOR_HTM", "WEALTHY_HTM", "NON_HTM"]:
        """
        Kaplan, Violante, & Weidner (2014) [VERIFY] Hand-to-Mouth classification using
        configurable paycheck buffer (`cfg.htm_paycheck_multiple`, default `1.0` paycheck).
        """
        total_liquid = sheet.liquid_cash + sheet.escrow_cash
        total_illiquid = sheet.illiquid_capital + sheet.escrow_capital
        paycheck_cutoff = cfg.htm_paycheck_multiple * max(
            sheet.base_wage, float(consumable_market_price)
        )

        is_htm = (total_liquid <= paycheck_cutoff) or (
            total_liquid <= sheet.borrowing_limit_b_bar + paycheck_cutoff
        )
        if not is_htm:
            return "NON_HTM"
        if total_illiquid > 1e-6:
            return "WEALTHY_HTM"
        return "POOR_HTM"

    @staticmethod
    def compute_net_worth(
        sheet: HouseholdBalanceSheet,
        cfg: TwoAssetEconomyConfig,
        consumable_price: float,
        capital_price: Optional[float] = None,
    ) -> float:
        k_val = (
            float(capital_price)
            if capital_price is not None
            else cfg.capital_unit_par_value
        )
        total_cash = sheet.liquid_cash + sheet.escrow_cash
        total_k = sheet.illiquid_capital + sheet.escrow_capital
        total_c = sheet.consumable_inventory + sheet.escrow_consumable
        return round(total_cash + total_k * k_val + total_c * float(consumable_price), 6)
