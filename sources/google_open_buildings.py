"""Google Open Buildings V3 2D footprint source."""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
from shapely import box
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry
from tqdm import tqdm

from core.config import FetchPolicy
from core.entities import CanonicalProduct, VectorLayer
from core.geo import BoundingBox
from sources.base import DataSource, SourceRun
from utils.crs import UTM36N_EPSG, WGS84_EPSG, transform_bbox, transform_geometry
from utils.io import RawGeoStore

logger = logging.getLogger(__name__)


class GoogleOBSource(DataSource):
    """Extract high-confidence Egypt footprints from the public GeoParquet dataset."""

    name = "google_open_buildings"
    MIN_CONFIDENCE = 0.75
    BBOX_BUFFER_M = 50.0
    QUADKEY_ZOOM = 12
    GEOPARQUET_URL = (
        "https://data.source.coop/cholmes/google-open-buildings/"
        "geoparquet-by-country/country_iso=EG/EG.parquet"
    )
    LAYER_BUILDINGS = "google_open_buildings"

    def __init__(
        self,
        fetch_policy: FetchPolicy | None = None,
        *,
        raw_root: Path | str = Path("data/raw"),
    ) -> None:
        super().__init__(fetch_policy)
        self.raw_root = Path(raw_root)
        self._last_request_at: float | None = None

    def _throttle(self) -> None:
        interval = 1.0 / self.fetch_policy.rate_limit_per_second
        now = time.monotonic()
        if self._last_request_at is not None:
            wait = interval - (now - self._last_request_at)
            if wait > 0:
                time.sleep(wait)
        self._last_request_at = time.monotonic()

    @classmethod
    def _buffered_bounds(cls, bbox: BoundingBox) -> tuple[float, float, float, float]:
        from rasterio.warp import transform_bounds

        min_x, min_y, max_x, max_y = transform_bbox(
            bbox.bounds_tuple, src_epsg=WGS84_EPSG, dst_epsg=UTM36N_EPSG
        )
        return transform_bounds(
            UTM36N_EPSG,
            WGS84_EPSG,
            min_x - cls.BBOX_BUFFER_M,
            min_y - cls.BBOX_BUFFER_M,
            max_x + cls.BBOX_BUFFER_M,
            max_y + cls.BBOX_BUFFER_M,
            densify_pts=21,
        )

    @classmethod
    def _quadkeys(cls, bounds: tuple[float, float, float, float]) -> list[str]:
        west, south, east, north = bounds
        tiles = 1 << cls.QUADKEY_ZOOM
        max_latitude = 85.0511287798066

        def x_tile(lon: float) -> int:
            return min(tiles - 1, max(0, int((lon + 180.0) / 360.0 * tiles)))

        def y_tile(lat: float) -> int:
            latitude = min(max_latitude, max(-max_latitude, lat))
            mercator_y = math.asinh(math.tan(math.radians(latitude)))
            return min(
                tiles - 1,
                max(0, int((1.0 - mercator_y / math.pi) / 2.0 * tiles)),
            )

        def quadkey(x: int, y: int) -> str:
            digits: list[str] = []
            for level in range(cls.QUADKEY_ZOOM, 0, -1):
                mask = 1 << (level - 1)
                digits.append(str(int(bool(x & mask)) + 2 * int(bool(y & mask))))
            return "".join(digits)

        x_min, x_max = max(0, x_tile(west) - 1), min(tiles - 1, x_tile(east) + 1)
        y_min, y_max = max(0, y_tile(north) - 1), min(tiles - 1, y_tile(south) + 1)
        return sorted(
            quadkey(x, y)
            for x in range(x_min, x_max + 1)
            for y in range(y_min, y_max + 1)
        )

    def _raw_path(self, bbox: BoundingBox) -> Path:
        return self.raw_root / self.name / bbox.slug / "raw_buildings.geojson"

    def acquire(self, bbox: BoundingBox, *, force: bool = False) -> Path:
        raw_path = self._raw_path(bbox)
        if raw_path.is_file() and not force:
            logger.info("Using cached Google Open Buildings data at %s", raw_path)
            return raw_path

        try:
            import duckdb
        except ImportError as error:
            raise RuntimeError("Google Open Buildings acquisition requires duckdb") from error

        bounds = self._buffered_bounds(bbox)
        min_x, min_y, max_x, max_y = bounds
        wkt = box(*bounds).wkt.replace("'", "''")
        parquet_url = self.GEOPARQUET_URL.replace("'", "''")
        quadkeys = ", ".join(f"'{key}'" for key in self._quadkeys(bounds))
        query = f"""
            SELECT confidence, ST_AsGeoJSON(geometry) AS geometry_json
            FROM read_parquet('{parquet_url}')
            WHERE confidence >= {self.MIN_CONFIDENCE}
              AND quadkey IN ({quadkeys})
              AND ST_XMin(ST_Envelope(geometry)) <= {max_x}
              AND ST_XMax(ST_Envelope(geometry)) >= {min_x}
              AND ST_YMin(ST_Envelope(geometry)) <= {max_y}
              AND ST_YMax(ST_Envelope(geometry)) >= {min_y}
              AND ST_Intersects(geometry, ST_GeomFromText('{wkt}'))
        """
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = raw_path.with_name(f".{raw_path.name}.tmp")
        connection: Any = None
        feature_count = 0
        try:
            logger.info("Querying Google Open Buildings for bbox %s", bbox.slug)
            self._throttle()
            connection = duckdb.connect()
            for command in ("INSTALL httpfs", "LOAD httpfs", "INSTALL spatial", "LOAD spatial"):
                connection.execute(command)
            result = connection.execute(query)
            with temporary.open("w", encoding="utf-8") as stream, tqdm(
                desc="Google Open Buildings extract",
                unit="building",
                unit_scale=True,
                dynamic_ncols=True,
            ) as progress:
                stream.write('{"type":"FeatureCollection","features":[')
                first = True
                while rows := result.fetchmany(1000):
                    for confidence, geometry_json in rows:
                        if not isinstance(geometry_json, str):
                            raise ValueError("Google Open Buildings returned invalid geometry JSON")
                        if not first:
                            stream.write(",")
                        json.dump(
                            {
                                "type": "Feature",
                                "geometry": json.loads(geometry_json),
                                "properties": {"confidence": float(confidence)},
                            },
                            stream,
                            separators=(",", ":"),
                        )
                        first = False
                        feature_count += 1
                    progress.update(len(rows))
                stream.write("]}\n")
            temporary.replace(raw_path)
        finally:
            if connection is not None:
                connection.close()
            temporary.unlink(missing_ok=True)

        logger.info(
            "Extracted %d Google Open Buildings features to %s",
            feature_count,
            raw_path,
        )
        return raw_path

    def validate_raw(self, raw_path: Path) -> None:
        try:
            payload = json.loads(raw_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid Google Open Buildings extract {raw_path}") from error
        if not isinstance(payload, dict) or payload.get("type") != "FeatureCollection":
            raise ValueError(f"Expected a GeoJSON FeatureCollection in {raw_path}")
        features = payload.get("features")
        if not isinstance(features, list):
            raise ValueError(f"GeoJSON FeatureCollection has no features array: {raw_path}")
        for index, feature in enumerate(
            tqdm(features, desc="Validate Google OB extract", unit="feature")
        ):
            if not isinstance(feature, dict) or not isinstance(feature.get("geometry"), dict):
                raise ValueError(f"Invalid Google Open Buildings feature at index {index}")
            properties = feature.get("properties")
            confidence = properties.get("confidence") if isinstance(properties, dict) else None
            if (
                    isinstance(confidence, bool)
                    or not isinstance(confidence, (int, float))
                    or confidence < self.MIN_CONFIDENCE
            ):
                raise ValueError(
                    f"Feature {index} in {raw_path} does not meet "
                    f"confidence >= {self.MIN_CONFIDENCE}"
                )

    def normalize(self, raw_path: Path, bbox: BoundingBox) -> list[CanonicalProduct]:
        payload = json.loads(raw_path.read_text(encoding="utf-8"))
        study_area = box(*bbox.bounds_tuple)
        records: list[dict[str, Any]] = []
        geometries: list[BaseGeometry] = []
        features = payload["features"]
        for feature in tqdm(
            features,
            total=len(features),
            desc="Normalize Google Open Buildings",
            unit="feature",
        ):
            geometry: BaseGeometry = shape(feature["geometry"])
            clipped = geometry.intersection(study_area)
            if clipped.is_empty:
                continue
            properties = feature["properties"]
            parts = clipped.geoms if clipped.geom_type == "MultiPolygon" else [clipped]
            for polygon in parts:
                if polygon.geom_type != "Polygon" or polygon.area <= 0:
                    continue
                projected = transform_geometry(
                    polygon, src_epsg=WGS84_EPSG, dst_epsg=UTM36N_EPSG
                )
                records.append(
                    {
                        "confidence": float(properties["confidence"]),
                        "area_in_meters": float(projected.area),
                    }
                )
                geometries.append(projected)
        gdf = gpd.GeoDataFrame(
            records,
            columns=["confidence", "area_in_meters"],
            geometry=gpd.GeoSeries(geometries, crs=f"EPSG:{UTM36N_EPSG}"),
            crs=f"EPSG:{UTM36N_EPSG}",
        )
        logger.info("Normalized %d Google Open Buildings footprints", len(gdf))
        return [VectorLayer(gdf=gdf, layer_name=self.LAYER_BUILDINGS)]

    def persist_raw(self, products: list[CanonicalProduct], bbox: BoundingBox) -> None:
        store = RawGeoStore(self.raw_root, bbox.slug)
        for product in products:
            if not isinstance(product, VectorLayer):
                raise TypeError(
                    f"Google Open Buildings produced unsupported product: "
                    f"{type(product).__name__}"
                )
            store.write_vector_layer(product)

    def write_manifest(
        self, raw_path: Path, products: list[CanonicalProduct], bbox: BoundingBox
    ) -> SourceRun:
        artifacts: list[dict[str, Any]] = []
        row_counts: dict[str, int] = {}
        gpkg = self.raw_root / bbox.slug / "environment.gpkg"
        for product in products:
            if not isinstance(product, VectorLayer):
                raise TypeError(
                    f"Google Open Buildings produced unsupported product: "
                    f"{type(product).__name__}"
                )
            count = len(product.gdf)
            row_counts[product.layer_name] = count
            artifacts.append(
                {
                    "name": product.layer_name,
                    "path": str(gpkg),
                    "format": "GeoPackage",
                    "layer": product.layer_name,
                    "crs_epsg": UTM36N_EPSG,
                    "row_count": count,
                }
            )
        run = SourceRun.from_raw(
            self.name,
            raw_path,
            bbox.bounds_tuple,
            crs_epsg=UTM36N_EPSG,
            row_counts=row_counts,
            artifacts=artifacts,
            version_tag="Google Open Buildings V3",
        )
        RawGeoStore(self.raw_root, bbox.slug).update_manifest(run)
        return run
