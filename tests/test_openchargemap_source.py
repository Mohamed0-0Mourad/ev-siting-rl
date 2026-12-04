"""Offline tests for the OpenChargeMap source."""

from __future__ import annotations

import json
import urllib.parse
from io import BytesIO
from pathlib import Path

import pytest

from core.cli import SOURCE_CLASSES
from core.config import FetchPolicy
from core.geo import BoundingBox
from sources.openchargemap import OpenChargeMapSource
from utils.crs import UTM36N_EPSG, transform_point
from utils.io import RawGeoStore

TEST_BBOX = BoundingBox(
    min_lon=30.0,
    min_lat=30.0,
    max_lon=30.02,
    max_lat=30.02,
    slug="openchargemap-test-area",
)


def _source(tmp_path: Path, *, max_results: int = 500) -> OpenChargeMapSource:
    return OpenChargeMapSource(
        FetchPolicy(retries=0, backoff_seconds=0.01, rate_limit_per_second=100),
        max_results=max_results,
        raw_root=tmp_path / "data" / "raw",
    )


def test_acquire_requests_bbox_and_maxresults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert SOURCE_CLASSES["openchargemap"] is OpenChargeMapSource
    monkeypatch.setenv("OPENCHARGEMAP_API_KEY", "test-secret")
    requests: list[object] = []

    def fake_urlopen(request: object, timeout: int) -> BytesIO:
        requests.append(request)
        return BytesIO(b"[]")

    monkeypatch.setattr("sources.openchargemap.urllib.request.urlopen", fake_urlopen)
    source = _source(tmp_path)

    raw_path = source.acquire(TEST_BBOX)

    request = requests[0]
    query = urllib.parse.parse_qs(urllib.parse.urlparse(request.full_url).query)  # type: ignore[attr-defined]
    assert query["maxresults"] == ["500"]
    assert query["boundingbox"] == ["(30.02,30.0),(30.0,30.02)"]
    assert query["client"] == ["ev-siting-rl"]
    assert query["compact"] == ["false"]
    assert request.get_header("X-api-key") == "test-secret"  # type: ignore[attr-defined]
    assert json.loads(raw_path.read_text(encoding="utf-8")) == []


def test_warns_when_response_reaches_configured_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("OPENCHARGEMAP_API_KEY", "test-secret")
    payload = [{"ID": index} for index in range(2)]
    monkeypatch.setattr(
        "sources.openchargemap.urllib.request.urlopen",
        lambda request, timeout: BytesIO(json.dumps(payload).encode()),
    )
    source = _source(tmp_path, max_results=2)

    source.acquire(TEST_BBOX)

    assert "reached the configured max_results cap (2)" in caplog.text


def test_normalize_classifies_ac_and_dcfc_and_clips_to_bbox(tmp_path: Path) -> None:
    source = _source(tmp_path)
    path = tmp_path / "pois.json"
    path.write_text(
        json.dumps(
            [
                {
                    "ID": 1,
                    "AddressInfo": {
                        "Title": "AC",
                        "Longitude": 30.005,
                        "Latitude": 30.005,
                    },
                    "OperatorInfo": {"Title": "Operator"},
                    "Connections": [{"Quantity": 2, "PowerKW": 22.0}],
                },
                {
                    "ID": 2,
                    "AddressInfo": {
                        "Title": "DCFC",
                        "Longitude": 30.015,
                        "Latitude": 30.015,
                    },
                    "NumberOfPoints": 1,
                    "Connections": [{"PowerKW": 150.0}],
                },
                {
                    "ID": 3,
                    "AddressInfo": {
                        "Title": "Outside",
                        "Longitude": 30.03,
                        "Latitude": 30.03,
                    },
                    "Connections": [{"PowerKW": 350.0}],
                },
            ]
        ),
        encoding="utf-8",
    )

    [layer] = source.normalize(path, TEST_BBOX)
    assert layer.layer_name == "openchargemap_stations"
    assert layer.gdf.crs.to_epsg() == UTM36N_EPSG
    assert list(layer.gdf["ocm_id"]) == [1, 2]
    assert list(layer.gdf["charger_tier"]) == [1, 2]
    assert list(layer.gdf["num_points"]) == [2, 1]
    assert layer.gdf.loc[0, "title"] == "AC"
    expected = transform_point(30.005, 30.005)
    assert layer.gdf.loc[0, "geometry"].x == pytest.approx(expected[0])
    assert layer.gdf.loc[0, "geometry"].y == pytest.approx(expected[1])


def test_keyless_acquire_caches_empty_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENCHARGEMAP_API_KEY", raising=False)
    monkeypatch.setattr(OpenChargeMapSource, "_api_key", staticmethod(lambda: None))
    source = _source(tmp_path)

    run = source.ingest(TEST_BBOX)
    raw_path = tmp_path / "data" / "raw" / "openchargemap" / TEST_BBOX.slug / "pois.json"
    layer = RawGeoStore(tmp_path / "data" / "raw", TEST_BBOX.slug).read_vector_layer(
        "openchargemap_stations"
    )

    assert json.loads(raw_path.read_text(encoding="utf-8")) == []
    assert run.source_name == "openchargemap"
    assert "openchargemap" in RawGeoStore(
        tmp_path / "data" / "raw", TEST_BBOX.slug
    ).read_manifest()
    assert list(layer.gdf.columns) == [
        "ocm_id",
        "title",
        "operator",
        "num_points",
        "max_power_kw",
        "charger_tier",
        "geometry",
    ]
    assert layer.gdf.empty
    assert layer.gdf.crs.to_epsg() == UTM36N_EPSG
    assert not (tmp_path / "data" / "processed").exists()
