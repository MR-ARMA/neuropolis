"""
Typed 13-point `LifecycleEventBus` supporting priority-ordered middleware subscriptions.

Allows unforeseen future subsystems (`extensions/marl_trainer`, `spatial_mobility`,
`social_bus_mqtt`) to subscribe cleanly without editing `core/engine.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from neuropolis.core.contracts import LifecycleEvent
from neuropolis.core.protocols import IExtensionMiddleware

EventCallback = Callable[[Dict[str, Any]], None]


class UnknownLifecycleEventError(ValueError):
    """Raised when subscribing to or emitting an unregistered lifecycle event name."""


@dataclass(frozen=True)
class _SubscriptionEntry:
    priority: int
    order_index: int
    callback: EventCallback


def _coerce_event(event_name: str | LifecycleEvent) -> LifecycleEvent:
    if isinstance(event_name, LifecycleEvent):
        return event_name
    try:
        return LifecycleEvent(str(event_name).strip())
    except ValueError as exc:
        valid = [e.value for e in LifecycleEvent]
        raise UnknownLifecycleEventError(
            f"Unknown lifecycle event '{event_name}'. Valid events: {valid}"
        ) from exc


class LifecycleEventBus:
    """Synchronous, deterministic priority-ordered event bus across all 13 lifecycle hooks."""

    def __init__(self, record_trace: bool = False) -> None:
        self._subscribers: Dict[LifecycleEvent, List[_SubscriptionEntry]] = {
            ev: [] for ev in LifecycleEvent
        }
        self._next_order: int = 0
        self.record_trace: bool = bool(record_trace)
        self.event_trace: List[Tuple[str, int]] = []

    def subscribe(
        self,
        event_name: str | LifecycleEvent,
        callback: EventCallback,
        priority: int = 100,
    ) -> None:
        ev = _coerce_event(event_name)
        entry = _SubscriptionEntry(
            priority=int(priority),
            order_index=self._next_order,
            callback=callback,
        )
        self._next_order += 1
        bucket = self._subscribers[ev]
        bucket.append(entry)
        bucket.sort(key=lambda item: (item.priority, item.order_index))

    def unsubscribe(
        self,
        event_name: str | LifecycleEvent,
        callback: EventCallback,
    ) -> None:
        ev = _coerce_event(event_name)
        self._subscribers[ev] = [
            entry for entry in self._subscribers[ev] if entry.callback is not callback
        ]

    def emit(
        self,
        event_name: str | LifecycleEvent,
        payload: Dict[str, Any],
    ) -> None:
        ev = _coerce_event(event_name)
        subscribers = self._subscribers[ev]
        if self.record_trace:
            self.event_trace.append((ev.value, len(subscribers)))
        for entry in subscribers:
            entry.callback(payload)

    def register_extension(self, extension: IExtensionMiddleware) -> None:
        extension.register_hooks(self)

    def subscriber_count(self, event_name: Optional[str | LifecycleEvent] = None) -> int:
        if event_name is not None:
            return len(self._subscribers[_coerce_event(event_name)])
        return sum(len(entries) for entries in self._subscribers.values())

    def clear(self) -> None:
        for ev in LifecycleEvent:
            self._subscribers[ev].clear()
        self.event_trace.clear()
        self._next_order = 0
