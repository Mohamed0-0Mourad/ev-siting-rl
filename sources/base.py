"""Abstract ``DataSource`` contract outputting ``(rows, cols)`` grid arrays."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from core.geo import BoundingBox, GridSpec


class DataSource(ABC):
    """Contract for geospatial data sources feeding the EV siting environment.

    Subclasses (WorldPop, Overture, OpenChargeMap, OSM Power) are responsible
    for fetching raw data within a ``BoundingBox`` and rasterizing it onto the
    canonical ``(25, 25)`` ``GridSpec`` in UTM Zone 36N.
    """

    name: str

    @abstractmethod
    def fetch_raw(self, bbox: BoundingBox, out_dir: Path) -> Path:
        """Download or stage raw source artifacts into ``out_dir`` and return path."""

    @abstractmethod
    def build_grid_layer(self, raw_path: Path, grid: GridSpec) -> np.ndarray:
        """Transform raw data into a NumPy array of shape ``grid.shape``."""

    def validate_layer(self, array: np.ndarray, grid: GridSpec) -> np.ndarray:
        """Verify that a produced layer matches ``grid.shape``."""
        if array.shape != grid.shape:
            raise ValueError(
                f"Source {self.name!r} returned shape {array.shape}, expected {grid.shape}"
            )
        return array
