"""Singleton registry of ``DataSource`` instances for CLI and test injection."""

from __future__ import annotations

from typing import TypeVar

from sources.base import DataSource

T = TypeVar("T", bound=DataSource)

_store: dict[type[DataSource], DataSource] = {}


def get(cls: type[T]) -> T:
    """Return the singleton instance for ``cls``, creating it on first use."""
    if cls not in _store:
        _store[cls] = cls()
    return _store[cls]  # type: ignore[return-value]


def register(cls: type[DataSource], instance: DataSource) -> None:
    """Bind ``instance`` to ``cls`` (used by tests to inject fakes cleanly)."""
    _store[cls] = instance


def clear() -> None:
    """Drop all cached ``DataSource`` instances."""
    _store.clear()
