"""Singleton registry of ``DataSource`` instances for CLI and test injection."""

from __future__ import annotations

from typing import TypeVar

from sources.augmented_buildings import AugmentedBuildingsSource
from sources.base import DataSource
from sources.google_open_buildings import GoogleOBSource
from sources.openchargemap import OpenChargeMapSource
from sources.overture import OvertureSource
from sources.worldpop import WorldPopSource

T = TypeVar("T", bound=DataSource)

SOURCE_CLASSES: dict[str, type[DataSource]] = {
    "worldpop": WorldPopSource,
    "overture": OvertureSource,
    "google_open_buildings": GoogleOBSource,
    "augmented_buildings": AugmentedBuildingsSource,
    "openchargemap": OpenChargeMapSource,
}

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
