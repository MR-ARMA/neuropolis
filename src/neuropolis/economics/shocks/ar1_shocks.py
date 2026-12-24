"""
AR(1) Exogenous Macroeconomic Shock Plugin (`ar1_shocks`).

Implements all 4 preregistered shock regimes:
  - `NONE`
  - `TFP_SUBSISTENCE_CONTRACTION`
  - `ASYMMETRIC_WAGE_SHOCK`
  - `CAPITAL_YIELD_COLLAPSE`
  - `CREDIT_WEDGE_CRUNCH`
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from neuropolis.core.contracts import MacroShockConfig, MacroShockType
from neuropolis.core.registry import PluginNamespace, register_plugin


@register_plugin(PluginNamespace.SHOCKS, "ar1_shocks")
class AR1ShockGenerator:
    """Deterministic AR(1) shock intensity process implementing `IShockGenerator`."""

    plugin_name: str = "ar1_shocks"
    plugin_version: str = "3.0.0"

    def __init__(
        self,
        config: Optional[MacroShockConfig] = None,
        **params: Any,
    ) -> None:
        self.config: MacroShockConfig = (
            config if config is not None else MacroShockConfig(**params)
        )
        self.shock_intensity_s: float = 0.0
        self.tfp_multiplier: float = 1.0
        self.capital_yield_mult: float = 1.0
        self.credit_wedge_addon: float = 0.0
        self.wage_shock_intensity: float = 0.0

    def step(self, tick: int) -> Dict[str, float]:
        if self.config.shock_type == MacroShockType.NONE:
            self.shock_intensity_s = 0.0
            self.tfp_multiplier = 1.0
            self.capital_yield_mult = 1.0
            self.credit_wedge_addon = 0.0
            self.wage_shock_intensity = 0.0
            return self.current_state()

        in_window = (
            self.config.start_tick
            <= tick
            < (self.config.start_tick + self.config.duration_ticks)
        )
        s_t = min(
            1.0,
            self.config.persistence_rho * self.shock_intensity_s
            + (self.config.severity_sigma if in_window else 0.0),
        )
        self.shock_intensity_s = round(s_t, 6)

        self.tfp_multiplier = 1.0
        self.capital_yield_mult = 1.0
        self.credit_wedge_addon = 0.0
        self.wage_shock_intensity = 0.0

        if self.config.shock_type == MacroShockType.TFP_SUBSISTENCE_CONTRACTION:
            self.tfp_multiplier = round(max(0.35, 1.0 - 0.55 * s_t), 4)
        elif self.config.shock_type == MacroShockType.ASYMMETRIC_WAGE_SHOCK:
            self.wage_shock_intensity = self.shock_intensity_s
        elif self.config.shock_type == MacroShockType.CAPITAL_YIELD_COLLAPSE:
            self.capital_yield_mult = round(max(0.15, 1.0 - 0.80 * s_t), 4)
        elif self.config.shock_type == MacroShockType.CREDIT_WEDGE_CRUNCH:
            self.credit_wedge_addon = round(0.04 * s_t, 6)

        return self.current_state()

    def current_state(self) -> Dict[str, float]:
        return {
            "shock_intensity_s": self.shock_intensity_s,
            "tfp_multiplier": self.tfp_multiplier,
            "capital_yield_mult": self.capital_yield_mult,
            "credit_wedge_addon": self.credit_wedge_addon,
            "wage_shock_intensity": self.wage_shock_intensity,
        }

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "shock_type": self.config.shock_type.value,
            "start_tick": self.config.start_tick,
            "duration_ticks": self.config.duration_ticks,
            "severity_sigma": self.config.severity_sigma,
            "persistence_rho": self.config.persistence_rho,
        }
