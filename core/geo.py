"""Domain geospatial models: ``BoundingBox`` and ``GridSpec`` in UTM Zone 36N."""

from __future__ import annotations

import math
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator
from shapely import Polygon, box

from utils.crs import UTM36N_EPSG, WGS84_EPSG, transform_bbox, transform_point

if TYPE_CHECKING:
    from core.config import EnvConfig, StudyAreaConfig

# Egypt geographic sanity boundaries
EGYPT_LAT_MIN: float = 21.0
EGYPT_LAT_MAX: float = 32.5
EGYPT_LON_MIN: float = 24.0
EGYPT_LON_MAX: float = 37.0


class BoundingBox(BaseModel):
    """Study-area bounding box in WGS84 degrees with Egypt sanity validation."""

    min_lon: float = Field(description="West boundary (longitude, degrees)")
    min_lat: float = Field(description="South boundary (latitude, degrees)")
    max_lon: float = Field(description="East boundary (longitude, degrees)")
    max_lat: float = Field(description="North boundary (latitude, degrees)")
    slug: str = Field(default="west-cairo-10km", description="Human-readable identifier")

    @field_validator("min_lon", "max_lon")
    @classmethod
    def _lon_range(cls, value: float) -> float:
        if not (-180.0 <= value <= 180.0):
            raise ValueError(f"Longitude {value} outside [-180, 180]")
        return value

    @field_validator("min_lat", "max_lat")
    @classmethod
    def _lat_range(cls, value: float) -> float:
        if not (-90.0 <= value <= 90.0):
            raise ValueError(f"Latitude {value} outside [-90, 90]")
        return value

    @model_validator(mode="after")
    def _validate_order_and_egypt_bounds(self) -> BoundingBox:
        if self.min_lon >= self.max_lon:
            raise ValueError("min_lon must be < max_lon (west before east)")
        if self.min_lat >= self.max_lat:
            raise ValueError("min_lat must be < max_lat (south before north)")
        if self.min_lon < self.min_lat and self.max_lon < self.max_lat:
            raise ValueError(
                "bbox appears to have lat/lon swapped; expected "
                "[min_lon, min_lat, max_lon, max_lat]"
            )
        if not (EGYPT_LON_MIN <= self.min_lon and self.max_lon <= EGYPT_LON_MAX):
            raise ValueError(
                f"bbox longitude [{self.min_lon}, {self.max_lon}] is outside Egypt bounds "
                f"[{EGYPT_LON_MIN}, {EGYPT_LON_MAX}]"
            )
        if not (EGYPT_LAT_MIN <= self.min_lat and self.max_lat <= EGYPT_LAT_MAX):
            raise ValueError(
                f"bbox latitude [{self.min_lat}, {self.max_lat}] is outside Egypt bounds "
                f"[{EGYPT_LAT_MIN}, {EGYPT_LAT_MAX}]"
            )
        return self

    @classmethod
    def from_config(cls, config: EnvConfig | StudyAreaConfig) -> BoundingBox:
        """Construct from an ``EnvConfig`` or ``StudyAreaConfig``."""
        from core.config import StudyAreaConfig as _StudyAreaConfig

        study = config if isinstance(config, _StudyAreaConfig) else config.study_area
        west, south, east, north = study.bbox
        return cls(
            min_lon=west,
            min_lat=south,
            max_lon=east,
            max_lat=north,
            slug=study.slug,
        )

    @property
    def bounds_tuple(self) -> tuple[float, float, float, float]:
        """Return ``(min_lon, min_lat, max_lon, max_lat)``."""
        return (self.min_lon, self.min_lat, self.max_lon, self.max_lat)

    @property
    def as_shapely(self) -> Polygon:
        """Shapely Polygon of this bounding box in WGS84 degrees."""
        return box(self.min_lon, self.min_lat, self.max_lon, self.max_lat)

    def to_utm(self, target_epsg: int = UTM36N_EPSG) -> tuple[float, float, float, float]:
        """Project bounding box to UTM ``(min_x, min_y, max_x, max_y)`` in meters."""
        return transform_bbox(self.bounds_tuple, src_epsg=WGS84_EPSG, dst_epsg=target_epsg)

    @property
    def area_km2(self) -> float:
        """Area of the bounding box in km², computed in UTM projected space."""
        min_x, min_y, max_x, max_y = self.to_utm()
        return float(box(min_x, min_y, max_x, max_y).area / 1_000_000.0)


class GridSpec(BaseModel):
    """Fixed row-major ``rows x cols`` grid over a ``BoundingBox`` in UTM 36N.

    Row 0 is the northernmost row (increasing southward); col 0 is the westernmost
    column (increasing eastward).
    """

    bbox: BoundingBox
    rows: int = Field(default=25, gt=0)
    cols: int = Field(default=25, gt=0)
    crs_epsg: int = UTM36N_EPSG

    @classmethod
    def from_config(cls, config: EnvConfig) -> GridSpec:
        """Construct a ``GridSpec`` from a validated ``EnvConfig``."""
        return cls(
            bbox=BoundingBox.from_config(config),
            rows=config.grid.rows,
            cols=config.grid.cols,
            crs_epsg=config.study_area.target_crs_epsg,
        )

    @cached_property
    def utm_bounds(self) -> tuple[float, float, float, float]:
        """Projected ``(min_x, min_y, max_x, max_y)`` envelope in meters."""
        return self.bbox.to_utm(target_epsg=self.crs_epsg)

    @property
    def dx(self) -> float:
        """Cell width along easting (meters)."""
        min_x, _, max_x, _ = self.utm_bounds
        return (max_x - min_x) / self.cols

    @property
    def dy(self) -> float:
        """Cell height along northing (meters)."""
        _, min_y, _, max_y = self.utm_bounds
        return (max_y - min_y) / self.rows

    @property
    def shape(self) -> tuple[int, int]:
        """Grid shape ``(rows, cols)`` matching NumPy array indexing."""
        return (self.rows, self.cols)

    @property
    def num_cells(self) -> int:
        """Total number of grid cells (``rows * cols``)."""
        return self.rows * self.cols

    def to_cell(self, x: float, y: float) -> tuple[int, int]:
        """Map a UTM ``(x, y)`` coordinate to 0-based ``(row, col)`` indices."""
        min_x, min_y, max_x, max_y = self.utm_bounds
        if not (min_x <= x <= max_x and min_y <= y <= max_y):
            raise ValueError(
                f"UTM coordinate ({x:.1f}, {y:.1f}) is outside grid extent "
                f"x=[{min_x:.1f}, {max_x:.1f}], y=[{min_y:.1f}, {max_y:.1f}]"
            )
        col = min(math.floor((x - min_x) / self.dx), self.cols - 1)
        row = min(math.floor((max_y - y) / self.dy), self.rows - 1)
        return (row, col)

    def cell_center_utm(self, row: int, col: int) -> tuple[float, float]:
        """Return the UTM ``(easting, northing)`` center of cell ``(row, col)``."""
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise ValueError(f"Cell ({row}, {col}) out of bounds for shape {self.shape}")
        min_x, _, _, max_y = self.utm_bounds
        x = min_x + (col + 0.5) * self.dx
        y = max_y - (row + 0.5) * self.dy
        return (x, y)

    def cell_center_wgs84(self, row: int, col: int) -> tuple[float, float]:
        """Return the WGS84 ``(lon, lat)`` center of cell ``(row, col)``."""
        x, y = self.cell_center_utm(row, col)
        return transform_point(x, y, src_epsg=self.crs_epsg, dst_epsg=WGS84_EPSG)

    def cell_centers_utm(self) -> np.ndarray:
        """Return all cell centers in row-major order as an ``(N, 2)`` float64 array."""
        min_x, _, _, max_y = self.utm_bounds
        xs = min_x + (np.arange(self.cols, dtype=np.float64) + 0.5) * self.dx
        ys = max_y - (np.arange(self.rows, dtype=np.float64) + 0.5) * self.dy
        grid_x, grid_y = np.meshgrid(xs, ys)
        return np.column_stack([grid_x.ravel(), grid_y.ravel()])

    def pairwise_distance_matrix(self) -> np.ndarray:
        """Return Euclidean distance matrix of shape ``(N, N)`` in UTM meters."""
        centers = self.cell_centers_utm()
        diff = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
        return np.linalg.norm(diff, axis=-1)
