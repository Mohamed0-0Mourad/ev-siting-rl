"""Coordinate Reference System (CRS) helpers for WGS84 <-> UTM Zone 36N."""

from __future__ import annotations

from functools import cache

import numpy as np
import pyproj
import shapely
from shapely.geometry.base import BaseGeometry

WGS84_EPSG: int = 4326
UTM36N_EPSG: int = 32636


@cache
def get_transformer(
    src_epsg: int = WGS84_EPSG,
    dst_epsg: int = UTM36N_EPSG,
) -> pyproj.Transformer:
    """Return a cached ``pyproj.Transformer`` with consistent (x, y) axis ordering."""
    return pyproj.Transformer.from_crs(
        crs_from=src_epsg,
        crs_to=dst_epsg,
        always_xy=True,
    )


def transform_point(
    x: float,
    y: float,
    src_epsg: int = WGS84_EPSG,
    dst_epsg: int = UTM36N_EPSG,
) -> tuple[float, float]:
    """Reproject a single ``(x, y)`` coordinate pair."""
    out_x, out_y = get_transformer(src_epsg, dst_epsg).transform(x, y, errcheck=True)
    return (float(out_x), float(out_y))


def transform_bbox(
    bbox: tuple[float, float, float, float],
    src_epsg: int = WGS84_EPSG,
    dst_epsg: int = UTM36N_EPSG,
) -> tuple[float, float, float, float]:
    """Reproject a bounding box ``(min_x, min_y, max_x, max_y)`` via all four corners."""
    min_x, min_y, max_x, max_y = bbox
    xs = [min_x, max_x, min_x, max_x]
    ys = [min_y, min_y, max_y, max_y]
    new_xs, new_ys = get_transformer(src_epsg, dst_epsg).transform(xs, ys, errcheck=True)
    return (float(min(new_xs)), float(min(new_ys)), float(max(new_xs)), float(max(new_ys)))


def transform_geometry(
    geom: BaseGeometry,
    src_epsg: int = WGS84_EPSG,
    dst_epsg: int = UTM36N_EPSG,
) -> BaseGeometry:
    """Reproject any Shapely geometry from ``src_epsg`` to ``dst_epsg``."""
    transformer = get_transformer(src_epsg, dst_epsg)

    def _apply(coords: np.ndarray) -> np.ndarray:
        xs, ys = transformer.transform(coords[:, 0], coords[:, 1], errcheck=True)
        return np.column_stack([xs, ys])

    return shapely.transform(geom, _apply)
