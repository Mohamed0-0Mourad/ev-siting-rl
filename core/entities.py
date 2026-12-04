"""Canonical domain products produced by ``DataSource.normalize()`` in EPSG:32636."""

from __future__ import annotations

from dataclasses import dataclass

import affine
import geopandas as gpd
import numpy as np

from utils.crs import UTM36N_EPSG


@dataclass
class RasterLayer:
    """2D raster array with affine georeferencing in UTM Zone 36N."""

    data: np.ndarray
    transform: affine.Affine
    band_name: str
    crs_epsg: int = UTM36N_EPSG
    nodata: float | int | None = None

    def __post_init__(self) -> None:
        if self.data.ndim != 2:
            raise ValueError(f"RasterLayer data must be 2D, got shape {self.data.shape}")
        if self.crs_epsg != UTM36N_EPSG:
            raise ValueError(f"RasterLayer crs_epsg must be {UTM36N_EPSG}, got {self.crs_epsg}")


@dataclass
class VectorLayer:
    """GeoDataFrame wrapper representing a normalized vector layer in UTM Zone 36N."""

    gdf: gpd.GeoDataFrame
    layer_name: str
    crs_epsg: int = UTM36N_EPSG

    def __post_init__(self) -> None:
        if self.crs_epsg != UTM36N_EPSG:
            raise ValueError(f"VectorLayer crs_epsg must be {UTM36N_EPSG}, got {self.crs_epsg}")
        if self.gdf.crs is not None and self.gdf.crs.to_epsg() != self.crs_epsg:
            raise ValueError(
                f"VectorLayer '{self.layer_name}' GeoDataFrame CRS is "
                f"{self.gdf.crs.to_epsg()}, expected {self.crs_epsg}"
            )


CanonicalProduct = RasterLayer | VectorLayer
