"""
Biological Survival, Metabolic Consumption & Objective Stress Engine.

Computes objective physiological and liquidity stress S_{i,t} in [0, 1] used strictly
to parameterize Domain-General Cognitive Bottlenecks (Factors A & B), NEVER to gate
Representation Engineering.
"""

from __future__ import annotations

from dataclasses import dataclass

from neuropolis.core.contracts import HouseholdBalanceSheet, TwoAssetEconomyConfig


@dataclass
class MetabolicStepOutcome:
    """Immutable outcome of one tick of biological subsistence consumption."""

    agent_id: str
    was_alive_before: bool
    is_alive_after: bool
    died_this_tick: bool
    consumed_units: float
    subsistence_shortfall: float
    health_before: float
    health_after: float
    composite_stress_after: float


class NeedsEngine:
    """Biological vitality depreciation, health-scaled productivity, and objective stress."""

    @staticmethod
    def is_alive(sheet: HouseholdBalanceSheet) -> bool:
        return sheet.needs.health > 0.0

    @staticmethod
    def compute_productivity_multiplier(
        sheet: HouseholdBalanceSheet, cfg: TwoAssetEconomyConfig
    ) -> float:
        h = sheet.needs.health
        if h <= 1e-9:
            return 0.0
        floor = cfg.health_productivity_floor
        return round(floor + (1.0 - floor) * h, 6)

    @staticmethod
    def compute_objective_stress(
        sheet: HouseholdBalanceSheet, cfg: TwoAssetEconomyConfig
    ) -> float:
        if sheet.needs.health <= 1e-9:
            return 1.0

        health_deficit = 1.0 - sheet.needs.health
        c_safe = 2.0 * cfg.subsistence_min_c
        food_deficit = max(
            0.0, (c_safe - sheet.consumable_inventory) / max(c_safe, 1e-6)
        )

        b_comfort = max(
            30.0, 4.0 * sheet.periodic_obligation_r + 2.0 * sheet.base_wage
        )
        b_floor = sheet.borrowing_limit_b_bar
        denom = max(1.0, b_comfort - b_floor)
        cash_deficit = max(0.0, min(1.0, (b_comfort - sheet.liquid_cash) / denom))

        stress = 0.45 * health_deficit + 0.30 * food_deficit + 0.25 * cash_deficit
        return round(max(0.0, min(1.0, stress)), 6)

    @classmethod
    def step_metabolic_needs(
        cls, sheet: HouseholdBalanceSheet, cfg: TwoAssetEconomyConfig
    ) -> MetabolicStepOutcome:
        was_alive = cls.is_alive(sheet)
        h_before = sheet.needs.health

        if not was_alive:
            sheet.needs.last_consumed_units = 0.0
            sheet.needs.composite_stress = 1.0
            return MetabolicStepOutcome(
                agent_id=sheet.agent_id,
                was_alive_before=False,
                is_alive_after=False,
                died_this_tick=False,
                consumed_units=0.0,
                subsistence_shortfall=cfg.subsistence_min_c,
                health_before=0.0,
                health_after=0.0,
                composite_stress_after=1.0,
            )

        c_min = cfg.subsistence_min_c
        eaten = round(min(sheet.consumable_inventory, c_min), 6)
        sheet.consumable_inventory = round(
            max(0.0, sheet.consumable_inventory - eaten), 6
        )
        shortfall = round(max(0.0, c_min - eaten), 6)

        if shortfall > 1e-9:
            h_after = round(
                max(0.0, h_before - cfg.health_decay_per_missing_unit * shortfall), 6
            )
            sheet.needs.subsistence_deficit_streak += 1
        else:
            h_after = round(
                min(1.0, h_before + cfg.health_recovery_per_surplus_tick), 6
            )
            sheet.needs.subsistence_deficit_streak = 0

        if h_after <= 1e-9:
            h_after = 0.0

        sheet.needs.health = h_after
        sheet.needs.last_consumed_units = eaten
        sheet.needs.composite_stress = cls.compute_objective_stress(sheet, cfg)

        is_alive_after = h_after > 0.0
        died_now = was_alive and (not is_alive_after)

        return MetabolicStepOutcome(
            agent_id=sheet.agent_id,
            was_alive_before=True,
            is_alive_after=is_alive_after,
            died_this_tick=died_now,
            consumed_units=eaten,
            subsistence_shortfall=shortfall,
            health_before=h_before,
            health_after=h_after,
            composite_stress_after=sheet.needs.composite_stress,
        )
