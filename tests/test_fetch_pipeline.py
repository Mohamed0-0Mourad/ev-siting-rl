"""Offline unit tests for Issue #1: DataSource, registry, RawGeoStore, and ev-fetch CLI."""

from __future__ import annotations

from pathlib import Path

import affine
import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point

from core import cli
from core.config import load_config
from core.entities import CanonicalProduct, RasterLayer, VectorLayer
from core.geo import BoundingBox
from sources import registry
from sources.base import DataSource, SourceRun
from utils.crs import UTM36N_EPSG
from utils.io import RawGeoStore

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "env_config.yaml"


class FakeSource(DataSource):
    """Offline fake DataSource recording Template Method call order."""

    name = "fake"

    def __init__(self, store: RawGeoStore, raw_dir: Path) -> None:
        super().__init__()
        self.store = store
        self.raw_dir = raw_dir
        self.calls: list[str] = []

    def acquire(self, bbox: BoundingBox, *, force: bool = False) -> Path:
        self.calls.append("acquire")
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        raw_file = self.raw_dir / "raw.bin"
        raw_file.write_bytes(b"synthetic-raw-bytes")
        return raw_file

    def validate_raw(self, raw_path: Path) -> None:
        self.calls.append("validate_raw")
        assert raw_path.exists()

    def normalize(self, raw_path: Path, bbox: BoundingBox) -> list[CanonicalProduct]:
        self.calls.append("normalize")
        gdf = gpd.GeoDataFrame(
            {"name": ["station_a"]},
            geometry=[Point(300000.0, 3325000.0)],
            crs=f"EPSG:{UTM36N_EPSG}",
        )
        raster = RasterLayer(
            data=np.arange(9, dtype=np.float32).reshape(3, 3),
            transform=affine.Affine(100.0, 0.0, 300000.0, 0.0, -100.0, 3325300.0),
            band_name="counts",
            nodata=-1.0,
        )
        return [VectorLayer(gdf=gdf, layer_name="fake_points"), raster]

    def persist_raw(self, products: list[CanonicalProduct], bbox: BoundingBox) -> None:
        self.calls.append("persist_raw")
        for product in products:
            if isinstance(product, VectorLayer):
                self.store.write_vector_layer(product)
            elif isinstance(product, RasterLayer):
                self.store.write_raster_layer(self.name, product)

    def write_manifest(
        self,
        raw_path: Path,
        products: list[CanonicalProduct],
        bbox: BoundingBox,
    ) -> SourceRun:
        self.calls.append("write_manifest")
        run = SourceRun.from_raw(
            source_name=self.name,
            raw_path=raw_path,
            bbox=bbox.bounds_tuple,
            row_counts={"fake_points": 1},
            version_tag="test-v1",
        )
        self.store.update_manifest(run)
        return run


def test_datasource_ingest_executes_template_in_exact_order(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    bbox = BoundingBox.from_config(cfg)
    store = RawGeoStore(tmp_path, bbox.slug)
    src = FakeSource(store=store, raw_dir=tmp_path / "raw_stage")

    run = src.ingest(bbox)
    assert src.calls == ["acquire", "validate_raw", "normalize", "persist_raw", "write_manifest"]
    assert run.source_name == "fake"
    assert len(run.raw_sha256) == 64


def test_registry_singleton_and_override() -> None:
    registry.clear()

    class DummySource(FakeSource):
        pass

    # Register a concrete instance and verify singleton behavior
    inst1 = FakeSource(store=RawGeoStore(Path("/tmp"), "s"), raw_dir=Path("/tmp"))
    registry.register(DummySource, inst1)
    assert registry.get(DummySource) is inst1

    inst2 = FakeSource(store=RawGeoStore(Path("/tmp"), "s"), raw_dir=Path("/tmp"))
    registry.register(DummySource, inst2)
    assert registry.get(DummySource) is inst2
    registry.clear()


def test_raw_geo_store_roundtrip_and_manifest_preservation(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    bbox = BoundingBox.from_config(cfg)
    store = RawGeoStore(tmp_path, bbox.slug)

    # Vector round-trip in environment.gpkg
    gdf = gpd.GeoDataFrame(
        {"id": [1, 2]},
        geometry=[Point(300100.0, 3325100.0), Point(300200.0, 3325200.0)],
        crs=f"EPSG:{UTM36N_EPSG}",
    )
    gpkg_path = store.write_vector_layer(VectorLayer(gdf=gdf, layer_name="chargers"))
    assert gpkg_path == tmp_path / bbox.slug / "environment.gpkg"
    vec_out = store.read_vector_layer("chargers")
    assert len(vec_out.gdf) == 2
    assert vec_out.gdf.crs.to_epsg() == UTM36N_EPSG

    # Raster round-trip in <source>/<band>.tif
    arr = np.ones((4, 4), dtype=np.float32) * 7.5
    tf = affine.Affine(100.0, 0.0, 300000.0, 0.0, -100.0, 3325400.0)
    tif_path = store.write_raster_layer(
        "worldpop",
        RasterLayer(data=arr, transform=tf, band_name="population_counts_100m", nodata=-9999.0),
    )
    assert tif_path == tmp_path / bbox.slug / "worldpop" / "population_counts_100m.tif"
    ras_out = store.read_raster_layer("worldpop", "population_counts_100m")
    assert ras_out.crs_epsg == UTM36N_EPSG
    assert np.allclose(ras_out.data, arr)

    # Manifest updates preserve earlier sources
    raw_a = tmp_path / "a.bin"
    raw_b = tmp_path / "b.bin"
    raw_a.write_bytes(b"aaa")
    raw_b.write_bytes(b"bbb")
    store.update_manifest(SourceRun.from_raw("worldpop", raw_a, bbox.bounds_tuple))
    store.update_manifest(SourceRun.from_raw("overture", raw_b, bbox.bounds_tuple))

    manifest = store.read_manifest()
    assert set(manifest.keys()) == {"worldpop", "overture"}


def test_ev_fetch_cli_offline_and_unregistered_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry.clear()
    cfg = load_config(CONFIG_PATH)
    bbox = BoundingBox.from_config(cfg)
    store = RawGeoStore(tmp_path, bbox.slug)
    fake = FakeSource(store=store, raw_dir=tmp_path / "raw_stage")

    monkeypatch.setitem(cli.SOURCE_CLASSES, "fake", FakeSource)
    registry.register(FakeSource, fake)

    exit_code = cli.main(["--config", str(CONFIG_PATH), "--source", "fake"])
    assert exit_code == 0
    assert "fake" in store.read_manifest()

    # Unregistered source fails fast with non-zero exit code
    bad_code = cli.main(["--config", str(CONFIG_PATH), "--source", "nonexistent_source"])
    assert bad_code == 2
    registry.clear()
