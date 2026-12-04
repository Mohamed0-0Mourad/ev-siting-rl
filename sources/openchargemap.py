"""OpenChargeMap POI source for public EV charging stations."""

from __future__ import annotations

import http.client
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
from dotenv import load_dotenv
from shapely.geometry import Point, box
from tqdm import tqdm

from core.config import FetchPolicy
from core.entities import CanonicalProduct, VectorLayer
from core.geo import BoundingBox
from sources.base import DataSource, SourceRun
from utils.crs import UTM36N_EPSG, WGS84_EPSG, transform_point
from utils.io import RawGeoStore

logger = logging.getLogger(__name__)


class OpenChargeMapSource(DataSource):
    """Acquire, normalize, and persist OpenChargeMap charging-station POIs."""

    name = "openchargemap"
    url = "https://api.openchargemap.io/v3/poi/"
    version = "openchargemap-v3"
    retryable_status = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        fetch_policy: FetchPolicy | None = None,
        *,
        max_results: int = 500,
        raw_root: Path | str = Path("data/raw"),
    ) -> None:
        super().__init__(fetch_policy)
        if not 1 <= max_results <= 500:
            raise ValueError("max_results must be between 1 and 500")
        self.max_results = max_results
        self.raw_root = Path(raw_root)
        self._last_request_at: float | None = None

    @staticmethod
    def _api_key() -> str | None:
        """Read the key from the process environment or project ``.env`` file."""
        load_dotenv()
        key = os.environ.get("OPENCHARGEMAP_API_KEY")
        return key.strip() or None if key else None

    def _throttle(self) -> None:
        # OCM allows 100 calls/minute; this cap also applies to retry attempts.
        interval = max(1.0 / self.fetch_policy.rate_limit_per_second, 0.6)
        now = time.monotonic()
        if self._last_request_at is not None:
            wait = interval - (now - self._last_request_at)
            if wait > 0:
                time.sleep(wait)
        self._last_request_at = time.monotonic()

    def _cache_empty(self, raw_path: Path, reason: str) -> Path:
        logger.warning("%s: %s; caching an empty POI list", self.name, reason)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text("[]\n", encoding="utf-8")
        return raw_path

    def acquire(self, bbox: BoundingBox, *, force: bool = False) -> Path:
        """Fetch POIs to the bbox-specific JSON cache, or reuse an existing cache."""
        raw_path = self.raw_root / self.name / bbox.slug / "pois.json"
        if raw_path.is_file() and not force:
            logger.info("Using cached OpenChargeMap data at %s", raw_path)
            return raw_path

        api_key = self._api_key()
        if not api_key:
            return self._cache_empty(raw_path, "OPENCHARGEMAP_API_KEY is not set")

        params = {
            "output": "json",
            "boundingbox": (
                f"({bbox.max_lat},{bbox.min_lon}),"
                f"({bbox.min_lat},{bbox.max_lon})"
            ),
            "maxresults": self.max_results,
            "client": "ev-siting-rl",
            "compact": "false",
        }
        request_url = f"{self.url}?{urllib.parse.urlencode(params)}"
        request = urllib.request.Request(
            request_url,
            headers={
                "X-API-Key": api_key,
                "User-Agent": "ev-siting-rl/0.1",
                "Accept": "application/json",
            },
        )
        attempts = self.fetch_policy.retries + 1
        for attempt in range(attempts):
            self._throttle()
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    data = json.load(response)
                if not isinstance(data, list):
                    raise ValueError("OpenChargeMap response must be a JSON list")
                if len(data) >= self.max_results:
                    logger.warning(
                        "%s response reached the configured max_results cap (%d); "
                        "results may be truncated",
                        self.name,
                        self.max_results,
                    )
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                temporary_path = raw_path.with_suffix(".json.download")
                temporary_path.write_text(
                    json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                temporary_path.replace(raw_path)
                return raw_path
            except urllib.error.HTTPError as error:
                if error.code in {401, 403}:
                    return self._cache_empty(
                        raw_path, f"API authentication failed (HTTP {error.code})"
                    )
                if error.code not in self.retryable_status:
                    raise RuntimeError(
                        f"{self.name}: API request failed with HTTP {error.code}"
                    ) from error
                retry_detail = f"HTTP {error.code}"
            except (
                urllib.error.URLError,
                ConnectionError,
                TimeoutError,
                http.client.HTTPException,
            ) as error:
                retry_detail = type(error).__name__

            logger.warning(
                "%s fetch attempt %d/%d failed (%s)",
                self.name,
                attempt + 1,
                attempts,
                retry_detail,
            )
            if attempt < attempts - 1:
                time.sleep(self.fetch_policy.backoff_seconds * (2**attempt))

        raise RuntimeError(
            f"{self.name}: API request failed after {attempts} attempts ({retry_detail})"
        )

    def validate_raw(self, raw_path: Path) -> None:
        """Ensure the cached OpenChargeMap payload is a JSON list."""
        if not raw_path.is_file():
            raise ValueError(f"OpenChargeMap JSON does not exist: {raw_path}")
        try:
            data = json.loads(raw_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid OpenChargeMap JSON: {raw_path}") from error
        if not isinstance(data, list):
            raise ValueError(f"OpenChargeMap JSON must contain a list: {raw_path}")

    @staticmethod
    def _number(value: Any) -> float | None:
        if value is None or isinstance(value, bool):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _station_row(cls, poi: dict[str, Any]) -> dict[str, Any] | None:
        address = poi.get("AddressInfo") or {}
        longitude = cls._number(address.get("Longitude"))
        latitude = cls._number(address.get("Latitude"))
        try:
            ocm_id = int(poi["ID"])
        except (KeyError, TypeError, ValueError):
            return None
        if longitude is None or latitude is None:
            return None

        connections = poi.get("Connections") or []
        if not isinstance(connections, list):
            connections = []
        quantities = [
            cls._number(connection.get("Quantity"))
            for connection in connections
            if isinstance(connection, dict)
        ]
        valid_quantities = [quantity for quantity in quantities if quantity is not None]
        number_of_points = cls._number(poi.get("NumberOfPoints"))
        if number_of_points is None:
            number_of_points = sum(valid_quantities) if valid_quantities else 1
        powers = [
            cls._number(connection.get("PowerKW"))
            for connection in connections
            if isinstance(connection, dict)
        ]
        valid_powers = [power for power in powers if power is not None]
        max_power = max(valid_powers) if valid_powers else 22.0

        operator_info = poi.get("OperatorInfo") or {}
        operator = operator_info.get("Title") if isinstance(operator_info, dict) else None
        return {
            "ocm_id": ocm_id,
            "title": str(address.get("Title") or ""),
            "operator": str(operator) if operator is not None else None,
            "num_points": int(number_of_points),
            "max_power_kw": float(max_power),
            "charger_tier": 1 if max_power < 50.0 else 2,
            "geometry": Point(*transform_point(longitude, latitude, WGS84_EPSG, UTM36N_EPSG)),
        }

    def normalize(self, raw_path: Path, bbox: BoundingBox) -> list[CanonicalProduct]:
        """Convert POIs to clipped charger features in EPSG:32636."""
        raw_data = json.loads(raw_path.read_text(encoding="utf-8"))
        records: list[dict[str, Any]] = []
        for poi in tqdm(raw_data, desc="Normalizing OpenChargeMap POIs", unit="poi"):
            if isinstance(poi, dict):
                row = self._station_row(poi)
                if row is not None:
                    records.append(row)

        columns = [
            "ocm_id",
            "title",
            "operator",
            "num_points",
            "max_power_kw",
            "charger_tier",
            "geometry",
        ]
        if records:
            gdf = gpd.GeoDataFrame(records, columns=columns, crs=f"EPSG:{UTM36N_EPSG}")
            min_x, min_y, max_x, max_y = bbox.to_utm()
            projected_bbox = box(min_x, min_y, max_x, max_y)
            gdf = gdf.loc[gdf.geometry.map(projected_bbox.covers)].copy()
            gdf["ocm_id"] = gdf["ocm_id"].astype("int64")
            gdf["title"] = gdf["title"].astype("string").astype(str)
            gdf["operator"] = gdf["operator"].astype("object")
            gdf["num_points"] = gdf["num_points"].astype("int64")
            gdf["max_power_kw"] = gdf["max_power_kw"].astype("float64")
            gdf["charger_tier"] = gdf["charger_tier"].astype("int64")
        else:
            gdf = gpd.GeoDataFrame(
                {
                    "ocm_id": pd.Series(dtype="int64"),
                    "title": pd.Series(dtype="object"),
                    "operator": pd.Series(dtype="object"),
                    "num_points": pd.Series(dtype="int64"),
                    "max_power_kw": pd.Series(dtype="float64"),
                    "charger_tier": pd.Series(dtype="int64"),
                },
                geometry=gpd.GeoSeries([], crs=f"EPSG:{UTM36N_EPSG}"),
                crs=f"EPSG:{UTM36N_EPSG}",
            )
        return [VectorLayer(gdf=gdf, layer_name="openchargemap_stations")]

    def persist_raw(self, products: list[CanonicalProduct], bbox: BoundingBox) -> None:
        """Persist the station layer into the bbox-specific raw GeoPackage."""
        store = RawGeoStore(self.raw_root, bbox.slug)
        for product in products:
            if not isinstance(product, VectorLayer):
                raise TypeError(
                    f"OpenChargeMap produced unsupported product: {type(product).__name__}"
                )
            store.write_vector_layer(product)

    def write_manifest(
        self,
        raw_path: Path,
        products: list[CanonicalProduct],
        bbox: BoundingBox,
    ) -> SourceRun:
        """Record source checksum and GeoPackage layer metadata in the raw manifest."""
        artifacts: list[dict[str, Any]] = []
        row_counts: dict[str, int] = {}
        for product in products:
            if not isinstance(product, VectorLayer):
                raise TypeError(
                    f"OpenChargeMap produced unsupported product: {type(product).__name__}"
                )
            artifacts.append(
                {
                    "name": product.layer_name,
                    "path": str(self.raw_root / bbox.slug / "environment.gpkg"),
                    "format": "GeoPackage",
                    "layer": product.layer_name,
                    "crs_epsg": product.crs_epsg,
                }
            )
            row_counts[product.layer_name] = len(product.gdf)
        run = SourceRun.from_raw(
            source_name=self.name,
            raw_path=raw_path,
            bbox=bbox.bounds_tuple,
            crs_epsg=UTM36N_EPSG,
            row_counts=row_counts,
            artifacts=artifacts,
            version_tag=self.version,
        )
        RawGeoStore(self.raw_root, bbox.slug).update_manifest(run)
        return run
