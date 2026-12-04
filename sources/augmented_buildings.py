"""Two-dimensional conflation of Google and Overture building footprints."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
from shapely import STRtree
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from tqdm import tqdm

from core.config import FetchPolicy
from core.entities import CanonicalProduct, VectorLayer
from core.geo import BoundingBox
from sources.base import DataSource, SourceRun
from utils.crs import UTM36N_EPSG
from utils.io import RawGeoStore

logger = logging.getLogger(__name__)


class AugmentedBuildingsSource(DataSource):
    """Conflate 2D building polygons without any height or temporal raster processing."""

    name = "augmented_buildings"
    LAYER_NAME = "augmented_buildings"
    BUFFER_M = 4.5
    MIN_IOU = 0.15
    MIN_GOOGLE_COVERAGE = 0.35
    MIN_AREA_RATIO = 0.40
    SCORE_MARGIN = 0.02
    GAP_FILL_MAX_COVERAGE = 0.10
    OUTPUT_COLUMNS = (
        "overture_id",
        "building_class",
        "building_subtype",
        "geometry_source",
        "match_method",
    )

    def __init__(
        self,
        fetch_policy: FetchPolicy | None = None,
        *,
        raw_root: Path | str = Path("data/raw"),
    ) -> None:
        super().__init__(fetch_policy)
        self.raw_root = Path(raw_root)

    def _gpkg_path(self, bbox: BoundingBox) -> Path:
        return self.raw_root / bbox.slug / "environment.gpkg"

    @staticmethod
    def _layer_names(gpkg_path: Path) -> set[str]:
        if not gpkg_path.is_file():
            return set()
        with sqlite3.connect(f"file:{gpkg_path}?mode=ro", uri=True) as connection:
            return {
                row[0]
                for row in connection.execute(
                    "SELECT table_name FROM gpkg_contents WHERE data_type = 'features'"
                )
            }

    def _load_inputs(
        self, bbox: BoundingBox
    ) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame | None]:
        gpkg = self._gpkg_path(bbox)
        layers = self._layer_names(gpkg)
        if "google_open_buildings" not in layers:
            raise ValueError(
                f"Google Open Buildings layer is missing from {gpkg}; "
                "run --source google_open_buildings first"
            )
        google = gpd.read_file(gpkg, layer="google_open_buildings")
        overture = (
            gpd.read_file(gpkg, layer="overture_buildings")
            if "overture_buildings" in layers
            else None
        )
        if overture is None:
            logger.warning(
                "No overture_buildings layer in %s; retaining Google geometry with "
                "null Overture attributes.",
                gpkg,
            )
        return self._validated(google, "Google buildings"), (
            self._validated(overture, "Overture buildings") if overture is not None else None
        )

    def acquire(self, bbox: BoundingBox, *, force: bool = False) -> Path:
        del force
        google, overture = self._load_inputs(bbox)
        raw_path = self.raw_root / self.name / bbox.slug / "conflation_inputs.json"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(
            json.dumps(
                {
                    "bbox": list(bbox.bounds_tuple),
                    "gpkg_path": str(self._gpkg_path(bbox)),
                    "google_count": len(google),
                    "overture_count": len(overture) if overture is not None else None,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return raw_path

    def validate_raw(self, raw_path: Path) -> None:
        try:
            descriptor = json.loads(raw_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid augmented-buildings descriptor: {raw_path}") from error
        if not isinstance(descriptor, dict) or not isinstance(descriptor.get("bbox"), list):
            raise ValueError(f"Invalid augmented-buildings descriptor: {raw_path}")

    def normalize(self, raw_path: Path, bbox: BoundingBox) -> list[CanonicalProduct]:
        descriptor = json.loads(raw_path.read_text(encoding="utf-8"))
        if descriptor.get("bbox") != list(bbox.bounds_tuple):
            raise ValueError("Augmented-buildings descriptor bbox differs from requested bbox")
        google, overture = self._load_inputs(bbox)
        conflated = self._conflate(google, overture)
        gdf = gpd.GeoDataFrame(
            conflated,
            columns=list(self.OUTPUT_COLUMNS),
            geometry=gpd.GeoSeries(
                [record["geometry"] for record in conflated],
                crs=f"EPSG:{UTM36N_EPSG}",
            ),
            crs=f"EPSG:{UTM36N_EPSG}",
        )
        return [VectorLayer(gdf=gdf, layer_name=self.LAYER_NAME)]

    @staticmethod
    def _validated(gdf: gpd.GeoDataFrame, name: str) -> gpd.GeoDataFrame:
        if gdf.crs is None:
            raise ValueError(f"{name} has no CRS")
        out = gdf.to_crs(UTM36N_EPSG).copy().reset_index(drop=True)
        valid = (
                out.geometry.notna()
                & ~out.geometry.is_empty
                & out.geometry.is_valid
                & out.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
                & (out.geometry.area > 0)
        )
        if not valid.all():
            raise ValueError(f"{name} contains invalid or non-polygon geometries")
        return out

    def _conflate(
        self, google: gpd.GeoDataFrame, overture: gpd.GeoDataFrame | None
    ) -> list[dict[str, Any]]:
        g_geometries = list(google.geometry)
        g_areas = [float(geometry.area) for geometry in g_geometries]
        result: list[dict[str, Any] | None] = [None] * len(google)
        if overture is None:
            logger.warning(
                "Overture buildings are unavailable; keeping Google footprints with "
                "null Overture attributes."
            )
        elif overture.empty:
            logger.warning("Overture buildings are empty; keeping Google footprints.")
        if overture is None or overture.empty:
            for index, (_, row) in enumerate(
                tqdm(
                    google.iterrows(),
                    total=len(google),
                    desc="Retain Google buildings",
                    unit="building",
                )
            ):
                result[index] = self._record(
                    row.geometry, None, "google_open_buildings", "unmatched"
                )
            return [record for record in result if record is not None]

        overture = overture.copy().reset_index(drop=True)
        for column in ("overture_id", "building_class", "building_subtype"):
            if column not in overture.columns:
                overture[column] = None
        o_geometries = list(overture.geometry)
        o_areas = [float(geometry.area) for geometry in o_geometries]
        buffered = [geometry.buffer(self.BUFFER_M) for geometry in o_geometries]
        tree = STRtree(buffered)
        representatives_g = [geometry.representative_point() for geometry in g_geometries]
        representatives_o = [geometry.representative_point() for geometry in o_geometries]

        overlap_matches: dict[int, tuple[int, float, str]] = {}
        overlap_ambiguous: set[int] = set()
        proximity_options: dict[int, list[tuple[int, float]]] = {}
        for g_idx, g_geom in enumerate(
            tqdm(
                g_geometries,
                total=len(g_geometries),
                desc="Match building footprints",
                unit="building",
            )
        ):
            candidates = sorted(int(index) for index in tree.query(g_geom))
            overlaps: list[tuple[int, float, float]] = []
            proximity: list[tuple[int, float]] = []
            for o_idx in candidates:
                o_geom = o_geometries[o_idx]
                intersection_area = float(g_geom.intersection(o_geom).area)
                google_coverage = intersection_area / max(g_areas[g_idx], 1e-12)
                union_area = g_areas[g_idx] + o_areas[o_idx] - intersection_area
                iou = intersection_area / max(union_area, 1e-12)
                distance = representatives_g[g_idx].distance(representatives_o[o_idx])
                if iou >= self.MIN_IOU or google_coverage >= self.MIN_GOOGLE_COVERAGE:
                    score = (
                            0.45 * iou
                            + 0.40 * google_coverage
                            + 0.15 * max(0.0, 1.0 - distance / 15.0)
                    )
                    overlaps.append((o_idx, score, iou))
                    continue
                area_ratio = min(g_areas[g_idx], o_areas[o_idx]) / max(
                    g_areas[g_idx], o_areas[o_idx]
                )
                if distance <= self.BUFFER_M and area_ratio >= self.MIN_AREA_RATIO:
                    score = 0.30 * (1.0 - distance / self.BUFFER_M) + 0.25 * area_ratio
                    proximity.append((o_idx, score))

            if overlaps:
                overlaps.sort(key=lambda item: (-item[1], str(overture.iloc[item[0]]["overture_id"])))
                if (
                        len(overlaps) > 1
                        and overlaps[0][1] - overlaps[1][1] <= self.SCORE_MARGIN
                ):
                    overlap_ambiguous.add(g_idx)
                else:
                    overlap_matches[g_idx] = (
                        overlaps[0][0],
                        overlaps[0][1],
                        "overlap",
                    )
            elif proximity:
                proximity.sort(
                    key=lambda item: (-item[1], str(overture.iloc[item[0]]["overture_id"]))
                )
                proximity_options[g_idx] = proximity

        selected_overture = {match[0] for match in overlap_matches.values()}
        ambiguous = set(overlap_ambiguous)
        proximity_best: dict[int, tuple[int, float]] = {}
        for g_idx, options in proximity_options.items():
            eligible = [option for option in options if option[0] not in selected_overture]
            if not eligible:
                continue
            if len(eligible) > 1 and eligible[0][1] - eligible[1][1] <= self.SCORE_MARGIN:
                ambiguous.add(g_idx)
                continue
            proximity_best[g_idx] = eligible[0]

        # Resolve proximity collisions globally so a footprint is transferred at most once.
        by_overture: dict[int, list[tuple[int, float]]] = {}
        for g_idx, (o_idx, score) in proximity_best.items():
            by_overture.setdefault(o_idx, []).append((g_idx, score))
        proximity_matches: dict[int, tuple[int, float]] = {}
        for o_idx, matches in by_overture.items():
            matches.sort(key=lambda item: (-item[1], item[0]))
            if len(matches) > 1 and matches[0][1] - matches[1][1] <= self.SCORE_MARGIN:
                ambiguous.update(g_idx for g_idx, _ in matches)
                continue
            proximity_matches[matches[0][0]] = (o_idx, matches[0][1])
            ambiguous.update(g_idx for g_idx, _ in matches[1:])

        selected_overture.update(o_idx for o_idx, _ in proximity_matches.values())
        for g_idx, (_, row) in enumerate(
            tqdm(
                google.iterrows(),
                total=len(google),
                desc="Build augmented layer",
                unit="building",
            )
        ):
            if g_idx in overlap_matches:
                o_idx = overlap_matches[g_idx][0]
                result[g_idx] = self._record(
                    row.geometry, overture.iloc[o_idx], "google_open_buildings", "overlap"
                )
            elif g_idx in proximity_matches:
                o_idx = proximity_matches[g_idx][0]
                result[g_idx] = self._record(
                    row.geometry, overture.iloc[o_idx], "google_open_buildings", "proximity"
                )
            else:
                method = "ambiguous" if g_idx in ambiguous else "unmatched"
                result[g_idx] = self._record(
                    row.geometry, None, "google_open_buildings", method
                )

        google_union = unary_union(g_geometries)
        for o_idx, geometry in enumerate(
            tqdm(
                o_geometries,
                total=len(o_geometries),
                desc="Check Overture gap-fill",
                unit="building",
            )
        ):
            if o_idx in selected_overture:
                continue
            coverage = float(geometry.intersection(google_union).area) / max(
                o_areas[o_idx], 1e-12
            )
            if coverage < self.GAP_FILL_MAX_COVERAGE:
                result.append(
                    self._record(
                        geometry,
                        overture.iloc[o_idx],
                        "overture_gap_fill",
                        "overture_gap_fill",
                    )
                )
        return [record for record in result if record is not None]

    @classmethod
    def _record(
        cls,
        geometry: BaseGeometry,
        overture_row: Any | None,
        geometry_source: str,
        match_method: str,
    ) -> dict[str, Any]:
        def attribute(name: str) -> str | None:
            if overture_row is None:
                return None
            value = overture_row.get(name)
            if value is None or pd.isna(value):
                return None
            return str(value)

        return {
            "overture_id": attribute("overture_id"),
            "building_class": attribute("building_class"),
            "building_subtype": attribute("building_subtype"),
            "geometry_source": geometry_source,
            "match_method": match_method,
            "geometry": geometry,
        }

    def persist_raw(self, products: list[CanonicalProduct], bbox: BoundingBox) -> None:
        store = RawGeoStore(self.raw_root, bbox.slug)
        for product in products:
            if not isinstance(product, VectorLayer):
                raise TypeError(
                    f"Augmented buildings produced unsupported product: "
                    f"{type(product).__name__}"
                )
            store.write_vector_layer(product)

    def write_manifest(
        self, raw_path: Path, products: list[CanonicalProduct], bbox: BoundingBox
    ) -> SourceRun:
        artifacts: list[dict[str, Any]] = []
        row_counts: dict[str, int] = {}
        gpkg = self._gpkg_path(bbox)
        for product in products:
            if not isinstance(product, VectorLayer):
                raise TypeError(
                    f"Augmented buildings produced unsupported product: "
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
            version_tag="2d-conflation-v1",
        )
        RawGeoStore(self.raw_root, bbox.slug).update_manifest(run)
        return run
