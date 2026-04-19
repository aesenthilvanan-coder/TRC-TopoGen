"""Simple object registry used to map config names to concrete classes."""

from __future__ import annotations

from typing import Any, Callable


class Registry:
    """A lightweight name to object registry."""

    def __init__(self) -> None:
        self._registry: dict[str, Any] = {}

    def register(self, name: str) -> Callable[[Any], Any]:
        def decorator(obj: Any) -> Any:
            self._registry[name] = obj
            return obj

        return decorator

    def get(self, name: str) -> Any:
        if name not in self._registry:
            raise KeyError(f"Unknown registry key: {name}")
        return self._registry[name]

    def available(self) -> list[str]:
        return sorted(self._registry.keys())
