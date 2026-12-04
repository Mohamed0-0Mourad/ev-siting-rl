"""Offline tests for the WorldPop raster source."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from core.cli import SOURCE_CLASSES, run_fetch
from core.config import FetchPolicy, StudyAreaConfig
from core.geo import BoundingBox
from sources import registry
from sources.worldpop import WorldPopSource
from utils.crs import UTM36N_EPSG
from utils.io import RawGeoStore

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "env_config.yaml"
TEST_BBOX = BoundingBox(
    min_lon=30.0,
    min_lat=30.0,
    max_lon=30.02,
    max_lat=30.02,
    slug="worldpop-test-area",
)


@pytest.fixture
def wgs84_geotiff(tmp_path: Path) -> Path:
    """Create a small synthetic WGS84 GeoTIFF covering the test bbox."""
    path = tmp_path / "synthetic_worldpop.tif"
    values = np.full((200, 200), 7, dtype=np.uint16)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=values.shape[0],
        width=values.shape[1],
        count=1,
        dtype=values.dtype,
        crs="EPSG:4326",
        transform=from_origin(29.99, 30.03, 0.0002, 0.0002),
        nodata=0,
    ) as dataset:
        dataset.write(values, 1)
    return path


def _mock_download(
    monkeypatch: pytest.MonkeyPatch,
    geotiff: Path,
) -> list[str]:
    contents = geotiff.read_bytes()
    requested_urls: list[str] = []

    def fake_urlopen(request: object) -> BytesIO:
        requested_urls.append(request.full_url)  # type: ignore[attr-defined]
        return BytesIO(contents)

    monkeypatch.setattr("sources.worldpop.urllib.request.urlopen", fake_urlopen)
    return requested_urls


def test_acquire_caches_and_force_redownloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wgs84_geotiff: Path,
) -> None:
    requested_urls = _mock_download(monkeypatch, wgs84_geotiff)
    source = WorldPopSource(
        FetchPolicy(retries=0, backoff_seconds=0.01, rate_limit_per_second=1_000_000),
        raw_root=tmp_path / "data" / "raw",
    )

    raw_path = source.acquire(TEST_BBOX)
    assert raw_path == tmp_path / "data" / "raw" / "worldpop" / "egypt_population_constrained.tif"
    assert raw_path.read_bytes() == wgs84_geotiff.read_bytes()
    assert source.acquire(TEST_BBOX) == raw_path
    assert len(requested_urls) == 1

    source.acquire(TEST_BBOX, force=True)
    assert requested_urls == [WorldPopSource.url, WorldPopSource.url]


def test_ingest_reprojects_and_persists_only_to_raw(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wgs84_geotiff: Path,
) -> None:
    _mock_download(monkeypatch, wgs84_geotiff)
    raw_root = tmp_path / "data" / "raw"
    source = WorldPopSource(
        FetchPolicy(retries=0, backoff_seconds=0.01, rate_limit_per_second=1_000_000),
        raw_root=raw_root,
    )

    run = source.ingest(TEST_BBOX)

    assert run.source_name == "worldpop"
    assert run.version_tag == "2026-R2025A-v1-constrained-100m"
    assert run.crs_epsg == UTM36N_EPSG
    assert run.artifacts[0]["path"] == str(
        raw_root / TEST_BBOX.slug / "worldpop" / "population_counts_100m.tif"
    )
    store = RawGeoStore(raw_root, TEST_BBOX.slug)
    layer = store.read_raster_layer("worldpop", "population_counts_100m")
    assert layer.crs_epsg == UTM36N_EPSG
    assert layer.data.ndim == 2
    assert layer.data.size > 0
    assert np.all(layer.data[layer.data != layer.nodata] == 7)
    assert abs(layer.transform.a) == 100
    assert abs(layer.transform.e) == 100

    manifest = store.read_manifest()["worldpop"]
    assert manifest["version_tag"] == "2026-R2025A-v1-constrained-100m"
    assert manifest["artifacts"] == run.artifacts
    assert not (tmp_path / "data" / "processed").exists()


def test_validate_raw_rejects_missing_or_unreadable_files(tmp_path: Path) -> None:
    source = WorldPopSource(raw_root=tmp_path / "raw")

    with pytest.raises(ValueError, match="does not exist"):
        source.validate_raw(tmp_path / "missing.tif")

    invalid = tmp_path / "invalid.tif"
    invalid.write_bytes(b"not a geotiff")
    with pytest.raises(ValueError, match="Corrupt or unreadable"):
        source.validate_raw(invalid)


def test_cli_registers_worldpop_and_uses_injected_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wgs84_geotiff: Path,
) -> None:
    assert SOURCE_CLASSES["worldpop"] is WorldPopSource
    _mock_download(monkeypatch, wgs84_geotiff)
    source = WorldPopSource(
        FetchPolicy(retries=0, backoff_seconds=0.01, rate_limit_per_second=1_000_000),
        raw_root=tmp_path / "raw",
    )
    registry.register(WorldPopSource, source)
    config = SimpleNamespace(
        study_area=StudyAreaConfig(
            bbox=TEST_BBOX.bounds_tuple,
            slug=TEST_BBOX.slug,
        ),
        fetch_policy=source.fetch_policy,
    )
    monkeypatch.setattr("core.cli.load_config", lambda _: config)
    try:
        runs = run_fetch(CONFIG_PATH, source="worldpop")
    finally:
        registry.clear()

    assert [run.source_name for run in runs] == ["worldpop"]
