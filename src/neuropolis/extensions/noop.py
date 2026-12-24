"""Strict zero-overhead identity extension plugin (`OFF` state for extensions slot)."""

from __future__ import annotations

from typing import Any, Dict

from neuropolis.core.protocols import ILifecycleEventBus
from neuropolis.core.registry import PluginNamespace, register_plugin


@register_plugin(PluginNamespace.EXTENSIONS, "noop")
class NoOpExtension:
    """Identity extension subscribing to zero lifecycle hooks."""

    plugin_name: str = "noop"
    plugin_version: str = "3.0.0"

    def __init__(self, **params: Any) -> None:
        self.params: Dict[str, Any] = dict(params)

    def register_hooks(self, bus: ILifecycleEventBus) -> None:
        return None

    def describe(self) -> Dict[str, Any]:
        return {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "mode": "identity_noop",
            "hooks_subscribed": 0,
        }
