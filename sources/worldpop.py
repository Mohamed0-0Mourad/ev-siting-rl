"""WorldPop constrained population raster source."""

from __future__ import annotations

import http.client
import logging
import time
import urllib.error
import urllib.request
from pathlib import Path

import affine
import numpy as np
import rasterio
from core.config import FetchPolicy
from core.entities import CanonicalProduct, RasterLayer
from core.geo import BoundingBox
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds
from sources.base import DataSource, SourceRun
from utils.crs import UTM36N_EPSG, WGS84_EPSG, transform_bbox
from utils.io import RawGeoStore

logger = logging.getLogger(__name__)


class WorldPopSource(DataSource):
    """Download, clip, and persist WorldPop constrained population counts."""

    name = "worldpop"
    resolution_m = 100
    version = "2026-R2025A-v1-constrained-100m"
    url = (
        "https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A/"
        "2026/EGY/v1/100m/constrained/egy_pop_2026_CN_100m_R2025A_v1.tif"
    )
    retryable_status = frozenset({429, 500, 502, 503, 504})
    user_agent = "ev-siting-rl/0.1 (research data pipeline)"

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

    def _fetch(self, url: str, destination: Path) -> Path:
        """Download atomically with the configured rate limit and retry policy."""
        policy = self.fetch_policy
        attempts = policy.retries + 1
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".download")
        last_error: Exception | None = None

        for attempt in range(attempts):
            self._throttle()
            try:
                request = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
                with urllib.request.urlopen(request) as response, temporary.open("wb") as stream:
                    for chunk in iter(lambda: response.read(1 << 20), b""):
                        stream.write(chunk)
                temporary.replace(destination)
                return destination
            except urllib.error.HTTPError as error:
                if error.code not in self.retryable_status:
                    raise
                last_error = error
            except (
                urllib.error.URLError,
                ConnectionError,
                TimeoutError,
                http.client.HTTPException,
            ) as error:
                last_error = error
            finally:
                temporary.unlink(missing_ok=True)

            logger.warning(
                "%s fetch attempt %d/%d failed: %s",
                self.name,
                attempt + 1,
                attempts,
                last_error,
            )
            if attempt < attempts - 1:
                time.sleep(policy.backoff_seconds * (2**attempt))

        raise RuntimeError(
            f"{self.name}: failed to fetch {url} after {attempts} attempts: {last_error}"
        ) from last_error

    def acquire(self, bbox: BoundingBox, *, force: bool = False) -> Path:
        """Return the cached national raster or download it when forced/missing."""
        del bbox
        raw_path = self.raw_root / self.name / "egypt_population_constrained.tif"
        if raw_path.exists() and not force:
            logger.info("Using cached WorldPop data at %s", raw_path)
            return raw_path
        logger.info("Downloading WorldPop raster from %s", self.url)
        return self._fetch(self.url, raw_path)

    def validate_raw(self, raw_path: Path) -> None:
        """Ensure the downloaded GeoTIFF exists and contains at least one band."""
        if not raw_path.is_file():
            raise ValueError(f"WorldPop GeoTIFF does not exist: {raw_path}")
        try:
            with rasterio.open(raw_path) as dataset:
                if dataset.count < 1:
                    raise ValueError(f"WorldPop GeoTIFF has no bands: {raw_path}")
        except rasterio.errors.RasterioIOError as error:
            raise ValueError(f"Corrupt or unreadable WorldPop GeoTIFF: {error}") from error

    def normalize(self, raw_path: Path, bbox: BoundingBox) -> list[CanonicalProduct]:
        """Clip to the requested area and warp to 100 m pixels in UTM 36N."""
        min_x, min_y, max_x, max_y = transform_bbox(
            bbox.bounds_tuple, src_epsg=WGS84_EPSG, dst_epsg=UTM36N_EPSG
        )
        width = int(np.ceil((max_x - min_x) / self.resolution_m))
        height = int(np.ceil((max_y - min_y) / self.resolution_m))
        if width < 1 or height < 1:
            raise ValueError("Study area is smaller than one WorldPop output pixel")

        destination_transform = affine.Affine(
            self.resolution_m, 0, min_x, 0, -self.resolution_m, max_y
        )
        nodata = -9999.0
        destination = np.full((height, width), nodata, dtype=np.float32)

        with rasterio.open(raw_path) as dataset:
            if dataset.crs is None:
                raise ValueError(f"WorldPop raster has no CRS: {raw_path}")
            source_bounds = transform_bounds(
                WGS84_EPSG,
                dataset.crs,
                *bbox.bounds_tuple,
                densify_pts=21,
            )
            try:
                window = from_bounds(*source_bounds, transform=dataset.transform)
            except ValueError as error:
                raise ValueError("Study area does not overlap the WorldPop raster") from error

            col_start = max(0, int(np.floor(window.col_off)))
            row_start = max(0, int(np.floor(window.row_off)))
            col_stop = min(dataset.width, int(np.ceil(window.col_off + window.width)))
            row_stop = min(dataset.height, int(np.ceil(window.row_off + window.height)))
            if col_stop <= col_start or row_stop <= row_start:
                raise ValueError("Study area does not overlap the WorldPop raster")

            source_window = rasterio.windows.Window(
                col_start, row_start, col_stop - col_start, row_stop - row_start
            )
            source = dataset.read(1, window=source_window)
            reproject(
                source=source,
                destination=destination,
                src_transform=dataset.window_transform(source_window),
                src_crs=dataset.crs,
                src_nodata=dataset.nodata,
                dst_transform=destination_transform,
                dst_crs=f"EPSG:{UTM36N_EPSG}",
                dst_nodata=nodata,
                resampling=Resampling.nearest,
            )

        if np.all((destination == nodata) | np.isnan(destination)):
            raise ValueError("WorldPop has no valid population pixels in the study area")

        return [
            RasterLayer(
                data=destination,
                transform=destination_transform,
                band_name="population_counts_100m",
                crs_epsg=UTM36N_EPSG,
                nodata=nodata,
            )
        ]

    def persist_raw(self, products: list[CanonicalProduct], bbox: BoundingBox) -> None:
        """Write normalized products beneath the bbox-specific raw data directory."""
        store = RawGeoStore(self.raw_root, bbox.slug)
        for product in products:
            if not isinstance(product, RasterLayer):
                product_type = type(product).__name__
                raise TypeError(f"WorldPop produced unsupported product type: {product_type}")
            store.write_raster_layer(self.name, product)

    def write_manifest(
        self,
        raw_path: Path,
        products: list[CanonicalProduct],
        bbox: BoundingBox,
    ) -> SourceRun:
        """Record raw checksum and normalized GeoTIFF provenance in the raw manifest."""
        artifacts: list[dict[str, object]] = []
        row_counts: dict[str, int] = {}
        output_dir = self.raw_root / bbox.slug / self.name
        for product in products:
            if not isinstance(product, RasterLayer):
                product_type = type(product).__name__
                raise TypeError(f"WorldPop produced unsupported product type: {product_type}")
            artifacts.append(
                {
                    "name": product.band_name,
                    "path": str(output_dir / f"{product.band_name}.tif"),
                    "format": "GeoTIFF",
                    "crs_epsg": product.crs_epsg,
                    "shape": list(product.data.shape),
                    "resolution_m": self.resolution_m,
                    "transform": list(product.transform)[:6],
                    "nodata": product.nodata,
                }
            )
            row_counts[product.band_name] = int(product.data.size)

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
