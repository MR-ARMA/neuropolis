"""Deterministic CDA sales tax institution remitting transaction taxes to PublicTreasury."""

from __future__ import annotations

from typing import Any, Dict, List

from neuropolis.core.contracts import TradeFill
from neuropolis.core.registry import PluginNamespace, register_plugin


@register_plugin(PluginNamespace.INSTITUTIONS, "sales_tax")
class SalesTaxInstitution:
    """
    Configures and audits per-transaction CDA sales tax remitted atomically to
    `PublicTreasury` during trade settlement.
    """

    plugin_name: str = "sales_tax"
    plugin_version: str = "3.0.0"

    def __init__(self, rate: float = 0.05) -> None:
        if not (0.0 <= float(rate) <= 0.50):
            raise ValueError(f"Sales tax rate must lie in [0.0, 0.50], got {rate}.")
        self.rate: float = float(rate)
        self.cumulative_tax_collected: float = 0.0

    def effective_tax_rate(self) -> float:
        return self.rate

    def step_end_of_tick(
        self, tick: int, ledger: Any, tick_events: Dict[str, Any]
    ) -> Dict[str, Any]:
        fills: List[TradeFill] = list(tick_events.get("fills", []))
        collected = round(sum(float(f.sales_tax_paid) for f in fills), 8)
        self.cumulative_tax_collected = round(
            self.cumulative_tax_collected + collected, 8
        )
        return {
            "sales_tax_rate": self.rate,
            "sales_tax_collected_this_tick": collected,
            "cumulative_sales_tax_collected": self.cumulative_tax_collected,
        }

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "rate": self.rate,
        }
