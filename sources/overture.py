"""Overture Maps vector layers for the study area."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import pyarrow.parquet as pq
from overturemaps import record_batch_reader
from shapely import from_wkb
from shapely.geometry.base import BaseGeometry
from tqdm import tqdm

from core.config import FetchPolicy
from core.entities import CanonicalProduct, VectorLayer
from core.geo import BoundingBox
from sources.base import DataSource, SourceRun
from utils.crs import UTM36N_EPSG, WGS84_EPSG, transform_geometry
from utils.io import RawGeoStore

logger = logging.getLogger(__name__)

RELEASE = "2026-10-21.0"
RELEASE_FILE = "RELEASE.json"

# Only fetch themes needed by this study; no building-height data is requested.
THEME_COLUMNS: dict[str, tuple[str, ...]] = {
    "building": ("id", "geometry", "class", "subtype", "sources"),
    "segment": ("id", "geometry", "class", "subtype"),
    "infrastructure": ("id", "geometry", "subtype", "class"),
    "land_use": ("id", "geometry", "class", "subtype"),
    "water": ("id", "geometry", "class", "subtype"),
    "place": (
        "id",
        "geometry",
        "basic_category",
        "taxonomy",
        "confidence",
        "brand",
        "operating_status",
    ),
}
LAYER_NAMES = (
    "overture_places",
    "overture_segments",
    "overture_buildings",
    "overture_water",
    "overture_exclusions",
    "overture_infrastructure",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _taxonomy_category(value: Any, key: str) -> str | None:
    """Extract a requested category from Overture's taxonomy struct."""
    if not isinstance(value, dict):
        return None
    category: Any = value.get(key)
    if key == "hierarchy" and isinstance(category, (list, tuple)):
        category = category[0] if category else None
    if isinstance(category, dict):
        category = category.get("category") or category.get("name") or category.get("value")
    return str(category) if category is not None and category != "" else None


def _brand_name(value: Any) -> str | None:
    if isinstance(value, dict):
        value = value.get("name") or value.get("brand")
    return str(value) if value not in (None, "") else None


def _source_dataset(value: Any) -> str | None:
    if isinstance(value, (list, tuple)) and value:
        value = value[0]
    if isinstance(value, dict):
        value = value.get("dataset")
    return str(value) if value not in (None, "") else None


def _geometry(value: Any) -> BaseGeometry | None:
    if value is None:
        return None
    return from_wkb(value) if isinstance(value, (bytes, bytearray, memoryview)) else None


def _parts(geometry: BaseGeometry, kinds: set[str]) -> list[BaseGeometry]:
    if geometry.geom_type in kinds:
        return [geometry]
    if geometry.geom_type.startswith("Multi") or geometry.geom_type == "GeometryCollection":
        return [part for item in geometry.geoms for part in _parts(item, kinds)]
    return []


class OvertureSource(DataSource):
    """Stream a pinned Overture release and persist six 2D vector layers."""

    name = "overture"

    def __init__(
        self,
        fetch_policy: FetchPolicy | None = None,
        *,
        raw_root: Path | str = Path("data/raw"),
        release: str = RELEASE,
        reader_factory: Any = record_batch_reader,
    ) -> None:
        super().__init__(fetch_policy)
        self.raw_root = Path(raw_root)
        self.release = release
        self.reader_factory = reader_factory

    def _raw_dir(self, bbox: BoundingBox) -> Path:
        if not bbox.slug or Path(bbox.slug).name != bbox.slug or bbox.slug in {".", ".."}:
            raise ValueError(f"Invalid bbox slug for raw-data path: {bbox.slug!r}")
        return self.raw_root / self.name / bbox.slug

    def acquire(self, bbox: BoundingBox, *, force: bool = False) -> Path:
        raw_dir = self._raw_dir(bbox)
        release_path = raw_dir / RELEASE_FILE
        cached: dict[str, Any] | None = None
        if release_path.is_file() and not force:
            try:
                cached = json.loads(release_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise ValueError(f"Invalid Overture release cache {release_path}") from error
            cached_release = cached.get("release")
            if cached_release != self.release:
                raise ValueError(
                    f"Cached Overture release {cached_release!r} does not match "
                    f"requested release {self.release!r}; use force to replace it"
                )

        raw_dir.mkdir(parents=True, exist_ok=True)
        themes: dict[str, dict[str, Any]] = {}
        if cached is not None:
            for theme, metadata in cached.get("themes", {}).items():
                path = raw_dir / str(metadata.get("file", ""))
                if path.is_file() and _sha256(path) == metadata.get("sha256"):
                    themes[theme] = metadata

        bounds = bbox.bounds_tuple
        with tqdm(
            total=len(THEME_COLUMNS),
            desc="Overture themes",
            unit="theme",
            dynamic_ncols=True,
        ) as progress:
            for theme in THEME_COLUMNS:
                progress.set_postfix_str(theme)
                if theme in themes:
                    progress.update(1)
                    continue
                reader = self.reader_factory(theme, bbox=bounds, release=self.release)
                if reader is None:
                    raise RuntimeError(f"Overture returned no reader for theme {theme!r}")
                table = reader.read_all()
                path = raw_dir / f"{theme}.parquet"
                temporary = path.with_suffix(".parquet.tmp")
                pq.write_table(table, temporary)
                temporary.replace(path)
                themes[theme] = {
                    "file": path.name,
                    "rows": table.num_rows,
                    "sha256": _sha256(path),
                }
                progress.update(1)

        record = {
            "source": self.name,
            "release": self.release,
            "bbox": list(bounds),
            "themes": themes,
            "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        temporary_record = release_path.with_suffix(".json.tmp")
        temporary_record.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        temporary_record.replace(release_path)
        return release_path

    def validate_raw(self, raw_path: Path) -> None:
        try:
            record = json.loads(raw_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Unreadable Overture release record: {raw_path}") from error
        if record.get("release") != self.release:
            raise ValueError(f"Unexpected Overture release in {raw_path}")
        themes = record.get("themes")
        if not isinstance(themes, dict) or set(themes) != set(THEME_COLUMNS):
            raise ValueError(f"Overture release record must contain themes {sorted(THEME_COLUMNS)}")
        for theme, required in THEME_COLUMNS.items():
            metadata = themes[theme]
            parquet_path = raw_path.parent / str(metadata.get("file", ""))
            if not parquet_path.is_file() or _sha256(parquet_path) != metadata.get("sha256"):
                raise ValueError(f"Missing or checksum-invalid Overture theme {theme!r}")
            missing = set(required) - set(pq.read_schema(parquet_path).names)
            if missing:
                raise ValueError(f"Overture {theme} is missing columns {sorted(missing)}")

    @staticmethod
    def _read(raw_path: Path, theme: str) -> Any:
        record = json.loads(raw_path.read_text(encoding="utf-8"))
        return pq.read_table(raw_path.parent / record["themes"][theme]["file"])

    @staticmethod
    def _project_clip(geometry: BaseGeometry, bbox: BoundingBox) -> BaseGeometry:
        clipped = geometry.intersection(bbox.as_shapely)
        if clipped.is_empty:
            return clipped
        return transform_geometry(clipped, src_epsg=WGS84_EPSG, dst_epsg=UTM36N_EPSG)

    def normalize(self, raw_path: Path, bbox: BoundingBox) -> list[CanonicalProduct]:
        building_table = self._read(raw_path, "building")
        segment_table = self._read(raw_path, "segment")
        infrastructure_table = self._read(raw_path, "infrastructure")
        land_use_table = self._read(raw_path, "land_use")
        water_table = self._read(raw_path, "water")
        place_table = self._read(raw_path, "place")

        layers: list[CanonicalProduct] = [
            self._places(place_table, bbox),
            self._segments(segment_table, bbox),
            self._buildings(building_table, bbox),
            self._water(water_table, bbox),
            self._exclusions(land_use_table, bbox),
            self._infrastructure(infrastructure_table, bbox),
        ]
        return layers

    @staticmethod
    def _table_values(table: Any, name: str) -> list[Any]:
        return table[name].to_pylist() if name in table.column_names else [None] * table.num_rows

    def _buildings(self, table: Any, bbox: BoundingBox) -> VectorLayer:
        columns = ("overture_id", "building_class", "building_subtype", "source_dataset")
        ids = self._table_values(table, "id")
        classes = self._table_values(table, "class")
        subtypes = self._table_values(table, "subtype")
        sources = self._table_values(table, "sources")
        records: list[dict[str, Any]] = []
        geometries: list[BaseGeometry] = []
        rows = zip(self._table_values(table, "geometry"), ids, classes, subtypes, sources)
        for values in tqdm(rows, total=table.num_rows, desc="Overture buildings", unit="feature"):
            geometry = _geometry(values[0])
            if geometry is None:
                continue
            clipped = self._project_clip(geometry, bbox)
            for polygon in _parts(clipped, {"Polygon"}):
                if polygon.area > 0:
                    records.append(
                        {
                            "overture_id": str(values[1]) if values[1] is not None else None,
                            "building_class": values[2],
                            "building_subtype": values[3],
                            "source_dataset": _source_dataset(values[4]),
                        }
                    )
                    geometries.append(polygon)
        return self._make_layer("overture_buildings", columns, records, geometries)

    def _segments(self, table: Any, bbox: BoundingBox) -> VectorLayer:
        columns = ("overture_id", "road_class", "subtype")
        ids = self._table_values(table, "id")
        classes = self._table_values(table, "class")
        subtypes = self._table_values(table, "subtype")
        records: list[dict[str, Any]] = []
        geometries: list[BaseGeometry] = []
        rows = zip(self._table_values(table, "geometry"), ids, classes, subtypes)
        for values in tqdm(rows, total=table.num_rows, desc="Overture segments", unit="feature"):
            if values[3] == "rail":
                continue
            geometry = _geometry(values[0])
            if geometry is None:
                continue
            clipped = self._project_clip(geometry, bbox)
            for line in _parts(clipped, {"LineString"}):
                if line.length > 0:
                    records.append(
                        {
                            "overture_id": str(values[1]) if values[1] is not None else None,
                            "road_class": values[2],
                            "subtype": values[3],
                        }
                    )
                    geometries.append(line)
        return self._make_layer("overture_segments", columns, records, geometries)

    def _infrastructure(self, table: Any, bbox: BoundingBox) -> VectorLayer:
        columns = ("overture_id", "infrastructure_class", "subtype")
        ids = self._table_values(table, "id")
        classes = self._table_values(table, "class")
        subtypes = self._table_values(table, "subtype")
        records: list[dict[str, Any]] = []
        geometries: list[BaseGeometry] = []
        rows = zip(self._table_values(table, "geometry"), ids, classes, subtypes)
        for values in tqdm(rows, total=table.num_rows, desc="Overture infrastructure", unit="feature"):
            if values[3] != "power":
                continue
            geometry = _geometry(values[0])
            if geometry is None:
                continue
            clipped = self._project_clip(geometry, bbox)
            if clipped.is_empty:
                continue
            records.append(
                {
                    "overture_id": str(values[1]) if values[1] is not None else None,
                    "infrastructure_class": values[2],
                    "subtype": values[3],
                }
            )
            geometries.append(clipped)
        return self._make_layer("overture_infrastructure", columns, records, geometries)

    def _water(self, table: Any, bbox: BoundingBox) -> VectorLayer:
        columns = ("overture_id", "water_class", "subtype")
        ids = self._table_values(table, "id")
        classes = self._table_values(table, "class")
        subtypes = self._table_values(table, "subtype")
        records: list[dict[str, Any]] = []
        geometries: list[BaseGeometry] = []
        rows = zip(self._table_values(table, "geometry"), ids, classes, subtypes)
        for values in tqdm(rows, total=table.num_rows, desc="Overture water", unit="feature"):
            geometry = _geometry(values[0])
            if geometry is None:
                continue
            clipped = self._project_clip(geometry, bbox)
            for polygon in _parts(clipped, {"Polygon"}):
                if polygon.area > 0:
                    records.append(
                        {
                            "overture_id": str(values[1]) if values[1] is not None else None,
                            "water_class": values[2],
                            "subtype": values[3],
                        }
                    )
                    geometries.append(polygon)
        return self._make_layer("overture_water", columns, records, geometries)

    def _exclusions(self, table: Any, bbox: BoundingBox) -> VectorLayer:
        columns = ("overture_id", "land_use_class", "subtype")
        ids = self._table_values(table, "id")
        classes = self._table_values(table, "class")
        subtypes = self._table_values(table, "subtype")
        records: list[dict[str, Any]] = []
        geometries: list[BaseGeometry] = []
        rows = zip(self._table_values(table, "geometry"), ids, classes, subtypes)
        for values in tqdm(rows, total=table.num_rows, desc="Overture exclusions", unit="feature"):
            category = str(values[2] or values[3] or "").lower()
            if category not in {"park", "school"}:
                continue
            geometry = _geometry(values[0])
            if geometry is None:
                continue
            clipped = self._project_clip(geometry, bbox)
            for polygon in _parts(clipped, {"Polygon"}):
                if polygon.area > 0:
                    records.append(
                        {
                            "overture_id": str(values[1]) if values[1] is not None else None,
                            "land_use_class": values[2],
                            "subtype": values[3],
                        }
                    )
                    geometries.append(polygon)
        return self._make_layer("overture_exclusions", columns, records, geometries)

    def _places(self, table: Any, bbox: BoundingBox) -> VectorLayer:
        columns = (
            "overture_id",
            "basic_category",
            "l0_category",
            "primary_category",
            "confidence",
            "brand",
        )
        ids = self._table_values(table, "id")
        basics = self._table_values(table, "basic_category")
        taxonomies = self._table_values(table, "taxonomy")
        confidences = self._table_values(table, "confidence")
        brands = self._table_values(table, "brand")
        operating_statuses = self._table_values(table, "operating_status")
        accepted_l0_categories = {
            "automotive",
            "shopping",
            "retail",
            "food_and_drink",
            "lodging",
            "health_and_medical",
            "education",
            "business_and_professional_services",
            "arts_and_entertainment",
        }
        records: list[dict[str, Any]] = []
        geometries: list[BaseGeometry] = []
        rows = zip(
            self._table_values(table, "geometry"),
            ids,
            basics,
            taxonomies,
            confidences,
            brands,
            operating_statuses,
        )
        for values in tqdm(rows, total=table.num_rows, desc="Overture places", unit="feature"):
            basic = str(values[2]).lower() if values[2] is not None else None
            l0_category = _taxonomy_category(values[3], "hierarchy")
            primary = _taxonomy_category(values[3], "primary")
            confidence = values[4]
            try:
                confidence = float(confidence) if confidence is not None else None
            except (TypeError, ValueError):
                confidence = None
            if values[6] == "permanently_closed" or (
                confidence is not None and confidence < 0.5
            ):
                continue
            if l0_category not in accepted_l0_categories and not (
                l0_category is None and basic is not None
            ):
                continue
            geometry = _geometry(values[0])
            if geometry is None:
                continue
            clipped = self._project_clip(geometry, bbox)
            if clipped.is_empty:
                continue
            if clipped.geom_type != "Point":
                clipped = clipped.representative_point()
            try:
                confidence = float(values[4]) if values[4] is not None else None
            except (TypeError, ValueError):
                confidence = None
            records.append(
                {
                    "overture_id": str(values[1]) if values[1] is not None else None,
                    "basic_category": basic,
                    "l0_category": l0_category,
                    "primary_category": primary,
                    "confidence": confidence,
                    "brand": _brand_name(values[5]),
                }
            )
            geometries.append(clipped)
        return self._make_layer("overture_places", columns, records, geometries)

    @staticmethod
    def _make_layer(
        name: str,
        columns: tuple[str, ...],
        records: list[dict[str, Any]],
        geometries: list[BaseGeometry],
    ) -> VectorLayer:
        gdf = gpd.GeoDataFrame(
            records,
            columns=list(columns),
            geometry=gpd.GeoSeries(geometries, crs=f"EPSG:{UTM36N_EPSG}"),
            crs=f"EPSG:{UTM36N_EPSG}",
        )
        return VectorLayer(gdf=gdf, layer_name=name)

    def persist_raw(self, products: list[CanonicalProduct], bbox: BoundingBox) -> None:
        store = RawGeoStore(self.raw_root, bbox.slug)
        for product in products:
            if not isinstance(product, VectorLayer):
                raise TypeError(f"Overture produced unsupported product: {type(product).__name__}")
            store.write_vector_layer(product)

    def write_manifest(
        self, raw_path: Path, products: list[CanonicalProduct], bbox: BoundingBox
    ) -> SourceRun:
        artifacts: list[dict[str, Any]] = []
        row_counts: dict[str, int] = {}
        gpkg = self.raw_root / bbox.slug / "environment.gpkg"
        for product in products:
            if not isinstance(product, VectorLayer):
                raise TypeError(f"Overture produced unsupported product: {type(product).__name__}")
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
            version_tag=self.release,
        )
        RawGeoStore(self.raw_root, bbox.slug).update_manifest(run)
        return run
