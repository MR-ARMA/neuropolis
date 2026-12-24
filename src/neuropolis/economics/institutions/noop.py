"""Strict identity institution plugin (`OFF` state for institutional rules)."""

from __future__ import annotations

from typing import Any, Dict

from neuropolis.core.registry import PluginNamespace, register_plugin


@register_plugin(PluginNamespace.INSTITUTIONS, "noop")
class NoOpInstitution:
    """Zero-overhead identity institution performing no ledger mutations."""

    plugin_name: str = "noop"
    plugin_version: str = "3.0.0"

    def __init__(self, **params: Any) -> None:
        self.params: Dict[str, Any] = dict(params)

    def step_end_of_tick(
        self, tick: int, ledger: Any, tick_events: Dict[str, Any]
    ) -> Dict[str, Any]:
        return {}

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "mode": "identity_noop",
        }
