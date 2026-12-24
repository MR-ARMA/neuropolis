"""
Auto-discovery PluginRegistry powered by `@register_plugin` and `pkgutil.walk_packages`.

Dropping a new `.py` plugin module into any subsystem package automatically registers it
without modifying `engine.py`, `container.py`, or any `if/elif` dispatch block.
"""

from __future__ import annotations

from enum import Enum
import importlib
import inspect
import pkgutil
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Type, TypeVar

T = TypeVar("T")


class PluginRegistryError(Exception):
    """Base exception for plugin registration and resolution errors."""


class PluginRegistrationError(PluginRegistryError):
    """Raised on duplicate or malformed plugin registration."""


class PluginNotFoundError(PluginRegistryError, KeyError):
    """Raised when a requested plugin name does not exist in a namespace."""


class PluginNamespace(str, Enum):
    MODELS = "models"
    ATTENTION_STEERING = "attention_steering"
    DELIBERATION = "deliberation"
    MEMORY = "memory"
    MEMORY_STORAGE = "memory_storage"
    PROMPTING = "prompting"
    BRAINS = "brains"
    POLICIES = "policies"
    MARKETS = "markets"
    INSTITUTIONS = "institutions"
    SHOCKS = "shocks"
    POPULATIONS = "populations"
    TELEMETRY = "telemetry"
    BENCHMARKS = "benchmarks"
    EXTENSIONS = "extensions"


def _normalize_namespace(namespace: str | PluginNamespace) -> str:
    if isinstance(namespace, PluginNamespace):
        return namespace.value
    cleaned = str(namespace).strip().lower()
    if not cleaned:
        raise PluginRegistrationError("Plugin namespace must be a non-empty string.")
    return cleaned


def _normalize_name(name: str) -> str:
    cleaned = str(name).strip().lower()
    if not cleaned:
        raise PluginRegistrationError("Plugin name must be a non-empty string.")
    return cleaned


class PluginRegistry:
    """Thread-safe-by-convention, deterministic plugin registry with package auto-discovery."""

    def __init__(self) -> None:
        self._store: Dict[str, Dict[str, Type[Any]]] = {}
        self._discovered_packages: Set[str] = set()

    def register(
        self,
        namespace: str | PluginNamespace,
        name: str,
        plugin_cls: Type[T],
        *,
        override: bool = False,
    ) -> Type[T]:
        ns = _normalize_namespace(namespace)
        key = _normalize_name(name)
        if not inspect.isclass(plugin_cls):
            raise PluginRegistrationError(
                f"Registered target for ({ns}:{key}) must be a class, got {type(plugin_cls)!r}."
            )
        bucket = self._store.setdefault(ns, {})
        if key in bucket and bucket[key] is not plugin_cls and not override:
            raise PluginRegistrationError(
                f"Duplicate plugin '{key}' in namespace '{ns}': "
                f"existing={bucket[key].__module__}.{bucket[key].__name__}, "
                f"new={plugin_cls.__module__}.{plugin_cls.__name__}."
            )
        bucket[key] = plugin_cls
        setattr(plugin_cls, "_plugin_namespace", ns)  # noqa: B010
        setattr(plugin_cls, "_plugin_name", key)  # noqa: B010
        return plugin_cls

    def get(self, namespace: str | PluginNamespace, name: str) -> Type[Any]:
        ns = _normalize_namespace(namespace)
        key = _normalize_name(name)
        bucket = self._store.get(ns, {})
        if key not in bucket:
            available = sorted(bucket.keys())
            raise PluginNotFoundError(
                f"Plugin '{key}' not found in namespace '{ns}'. "
                f"Available plugins: {available}"
            )
        return bucket[key]

    def has(self, namespace: str | PluginNamespace, name: str) -> bool:
        ns = _normalize_namespace(namespace)
        key = _normalize_name(name)
        return key in self._store.get(ns, {})

    def create(
        self,
        namespace: str | PluginNamespace,
        name: str,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        plugin_cls = self.get(namespace, name)
        return plugin_cls(*args, **kwargs)

    def list_plugins(
        self, namespace: Optional[str | PluginNamespace] = None
    ) -> Dict[str, List[str]]:
        if namespace is not None:
            ns = _normalize_namespace(namespace)
            return {ns: sorted(self._store.get(ns, {}).keys())}
        return {ns: sorted(bucket.keys()) for ns, bucket in sorted(self._store.items())}

    def discover(
        self,
        package_name: str = "neuropolis",
        *,
        force_rescan: bool = False,
        ignore_submodules: Optional[Iterable[str]] = None,
        strict: bool = True,
    ) -> List[str]:
        """
        Walks all submodules under `package_name` via `pkgutil.walk_packages` and imports
        them so `@register_plugin` decorators register automatically.
        """
        if package_name in self._discovered_packages and not force_rescan:
            return []

        ignored = set(ignore_submodules or ())
        root_pkg = importlib.import_module(package_name)
        pkg_paths: Optional[Sequence[str]] = getattr(root_pkg, "__path__", None)
        if pkg_paths is None:
            self._discovered_packages.add(package_name)
            return [package_name]

        imported_modules: List[str] = []
        prefix = f"{package_name}."
        for mod_info in pkgutil.walk_packages(path=list(pkg_paths), prefix=prefix):
            mod_name = mod_info.name
            short_leaf = mod_name.rsplit(".", maxsplit=1)[-1]
            if short_leaf.startswith("_") or mod_name in ignored or short_leaf in ignored:
                continue
            try:
                importlib.import_module(mod_name)
                imported_modules.append(mod_name)
            except Exception as exc:
                if strict:
                    raise PluginRegistrationError(
                        f"Auto-discovery failed importing plugin module '{mod_name}': {exc}"
                    ) from exc

        self._discovered_packages.add(package_name)
        return imported_modules

    def clear(self) -> None:
        self._store.clear()
        self._discovered_packages.clear()


PLUGIN_REGISTRY = PluginRegistry()


def register_plugin(
    namespace: str | PluginNamespace,
    name: str,
    *,
    registry: Optional[PluginRegistry] = None,
    override: bool = False,
) -> Callable[[Type[T]], Type[T]]:
    """Class decorator registering a concrete plugin class into `PLUGIN_REGISTRY`."""
    target_registry = registry if registry is not None else PLUGIN_REGISTRY

    def _decorator(cls: Type[T]) -> Type[T]:
        return target_registry.register(namespace, name, cls, override=override)

    return _decorator
