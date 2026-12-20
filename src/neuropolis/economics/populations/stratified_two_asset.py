"""
KVW-Calibrated Stratified Two-Asset Household Population Plugin.

Interleaves all 5 economic strata across a 12-agent cycle so both small local laptop
runs (`N=6`: 2 Producers, 1 Capitalist, 1 W-HtM, 1 P-HtM, 1 Arbitrageur) and cloud
runs (`N=12, 24, 48`: 25% Producer, 25% Capitalist, 16.7% W-HtM, 16.7% P-HtM,
16.7% Arbitrageur) preserve representative liquidity strata and positive surplus supply.
Applies calibrated Worker `ob_r = worker_obligation_wage_ratio * wage` (`0.58`) and
`borrowing_limit_income_multiple` (`-0.65`) closing `BUG-07`.
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Tuple
import numpy as np

from neuropolis.core.contracts import (
    HouseholdBalanceSheet,
    NeedsState,
    TwoAssetEconomyConfig,
)
from neuropolis.core.registry import PluginNamespace, register_plugin
from neuropolis.economics.physics.needs_engine import NeedsEngine

_STRATUM_CYCLE: Tuple[str, ...] = (
    "PRODUCER",
    "CAPITALIST",
    "WEALTHY_HTM",
    "POOR_HTM",
    "ARBITRAGEUR",
    "PRODUCER",
    "CAPITALIST",
    "WEALTHY_HTM",
    "POOR_HTM",
    "PRODUCER",
    "CAPITALIST",
    "ARBITRAGEUR",
)


@register_plugin(PluginNamespace.POPULATIONS, "stratified_two_asset")
class StratifiedTwoAssetPopulation:
    """Generates heterogeneous two-asset households calibrated to KVW (2014) [VERIFY] strata."""

    plugin_name: str = "stratified_two_asset"
    plugin_version: str = "3.0.0"

    def __init__(self, **params: Any) -> None:
        self.params: Dict[str, Any] = dict(params)

    def generate(
        self,
        num_agents: int,
        rng: np.random.Generator,
        economy_cfg: TwoAssetEconomyConfig,
    ) -> Dict[str, HouseholdBalanceSheet]:
        ids = [f"Agent_{i + 1:02d}" for i in range(int(num_agents))]
        rng.shuffle(ids)

        worker_ob_ratio = float(economy_cfg.worker_obligation_wage_ratio)
        households: Dict[str, HouseholdBalanceSheet] = {}

        for idx, aid in enumerate(ids):
            stratum = _STRATUM_CYCLE[idx % len(_STRATUM_CYCLE)]
            role: Literal["PRODUCER", "CAPITALIST", "WORKER", "ARBITRAGEUR"]

            if stratum == "PRODUCER":
                role = "PRODUCER"
                wage = round(float(np.clip(rng.normal(14.0, 1.5), 10.0, 18.0)), 2)
                cash = round(float(np.clip(rng.normal(65.0, 12.0), 35.0, 110.0)), 2)
                capital = round(float(rng.choice([0.5, 1.0, 1.5])), 2)
                consumable = round(float(np.clip(rng.normal(8.0, 1.5), 5.0, 12.0)), 2)
                prod_q = round(float(np.clip(rng.normal(5.2, 0.4), 4.2, 6.2)), 2)
                ob_r = round(0.32 * wage, 2)
                exposure = round(float(rng.uniform(0.55, 0.85)), 2)
            elif stratum == "CAPITALIST":
                role = "CAPITALIST"
                wage = round(float(np.clip(rng.normal(24.0, 3.0), 18.0, 32.0)), 2)
                cash = round(float(np.clip(rng.normal(140.0, 25.0), 85.0, 210.0)), 2)
                capital = round(float(np.clip(rng.normal(4.5, 1.0), 2.5, 7.0)), 2)
                consumable = round(float(rng.choice([1.0, 2.0])), 2)
                prod_q = 0.0
                ob_r = round(0.28 * wage, 2)
                exposure = round(float(rng.uniform(0.20, 0.45)), 2)
            elif stratum == "WEALTHY_HTM":
                role = "WORKER"
                wage = round(float(np.clip(rng.normal(16.0, 2.0), 12.0, 21.0)), 2)
                cash = round(float(np.clip(rng.normal(6.5, 2.0), 2.0, 10.0)), 2)
                capital = round(float(np.clip(rng.normal(3.5, 0.8), 2.0, 5.5)), 2)
                consumable = round(float(rng.choice([1.0, 2.0])), 2)
                prod_q = 0.0
                ob_r = round(worker_ob_ratio * wage, 2)
                exposure = round(float(rng.uniform(0.60, 0.90)), 2)
            elif stratum == "POOR_HTM":
                role = "WORKER"
                wage = round(float(np.clip(rng.normal(13.0, 1.5), 10.0, 17.0)), 2)
                cash = round(float(np.clip(rng.normal(5.5, 1.8), 2.0, 8.5)), 2)
                capital = 0.0
                consumable = round(float(rng.choice([1.0, 2.0])), 2)
                prod_q = 0.0
                ob_r = round(worker_ob_ratio * wage, 2)
                exposure = round(float(rng.uniform(0.75, 1.00)), 2)
            else:
                role = "ARBITRAGEUR"
                wage = round(float(np.clip(rng.normal(18.0, 2.0), 14.0, 23.0)), 2)
                cash = round(float(np.clip(rng.normal(85.0, 15.0), 50.0, 130.0)), 2)
                capital = round(float(np.clip(rng.normal(2.0, 0.5), 1.0, 3.5)), 2)
                consumable = round(float(np.clip(rng.normal(3.0, 0.8), 2.0, 5.0)), 2)
                prod_q = 0.0
                ob_r = round(0.35 * wage, 2)
                exposure = round(float(rng.uniform(0.40, 0.70)), 2)

            b_bar = round(economy_cfg.borrowing_limit_income_multiple * wage, 2)
            sheet = HouseholdBalanceSheet(
                agent_id=aid,
                role=role,
                liquid_cash=cash,
                escrow_cash=0.0,
                illiquid_capital=capital,
                escrow_capital=0.0,
                consumable_inventory=consumable,
                escrow_consumable=0.0,
                borrowing_limit_b_bar=b_bar,
                base_wage=wage,
                periodic_obligation_r=ob_r,
                base_consumable_production_q=prod_q,
                shock_exposure_e=exposure,
                needs=NeedsState(health=1.0, last_consumed_units=1.0),
            )
            sheet.needs.composite_stress = NeedsEngine.compute_objective_stress(
                sheet, economy_cfg
            )
            households[aid] = sheet

        return dict(sorted(households.items()))

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "stratum_cycle_len": len(_STRATUM_CYCLE),
        }
