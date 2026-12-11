"""Deterministic ``.npy`` and ``manifest.json`` tensor store for grid layers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import rasterio

from core.entities import RasterLayer, VectorLayer
from utils.crs import UTM36N_EPSG

if TYPE_CHECKING:
    from sources.base import SourceRun

MANIFEST_FILENAME = "manifest.json"


@dataclass(frozen=True)
class LayerManifestEntry:
    """Metadata record for a persisted ``.npy`` grid layer."""

    name: str
    filename: str
    shape: tuple[int, ...]
    dtype: str
    sha256: str
    crs_epsg: int


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TensorStore:
    """Deterministic on-disk store for processed ``(rows, cols)`` NumPy layers."""

    def __init__(self, root_dir: Path | str) -> None:
        self.root_dir = Path(root_dir)
        self.manifest_path = self.root_dir / MANIFEST_FILENAME

    def _read_manifest(self) -> dict[str, LayerManifestEntry]:
        if not self.manifest_path.exists():
            return {}
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return {
            name: LayerManifestEntry(
                name=entry["name"],
                filename=entry["filename"],
                shape=tuple(entry["shape"]),
                dtype=entry["dtype"],
                sha256=entry["sha256"],
                crs_epsg=entry["crs_epsg"],
            )
            for name, entry in raw.items()
            if name != "_metadata"
        }

    def _read_metadata(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {}
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        metadata = raw.get("_metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError(f"Invalid TensorStore metadata in {self.manifest_path}")
        return metadata

    def _write_manifest(
        self,
        entries: dict[str, LayerManifestEntry],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        serializable = {
            name: {**asdict(entry), "shape": list(entry.shape)}
            for name, entry in sorted(entries.items())
        }
        manifest_metadata = self._read_metadata() if metadata is None else metadata
        if manifest_metadata:
            serializable["_metadata"] = manifest_metadata
        self.manifest_path.write_text(
            json.dumps(serializable, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    def save_layer(
        self,
        name: str,
        array: np.ndarray,
        crs_epsg: int = UTM36N_EPSG,
    ) -> LayerManifestEntry:
        """Persist a NumPy array to ``<name>.npy`` and record its SHA-256 in ``manifest.json``."""
        if not name or "/" in name or "\\" in name:
            raise ValueError(f"Invalid layer name: {name!r}")
        self.root_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{name}.npy"
        target_path = self.root_dir / filename
        np.save(target_path, array, allow_pickle=False)

        entry = LayerManifestEntry(
            name=name,
            filename=filename,
            shape=tuple(int(dim) for dim in array.shape),
            dtype=str(array.dtype),
            sha256=_sha256_file(target_path),
            crs_epsg=crs_epsg,
        )
        entries = self._read_manifest()
        entries[name] = entry
        self._write_manifest(entries)
        return entry

    def save_metadata(self, metadata: dict[str, Any]) -> None:
        """Persist store-level metadata without changing existing layer entries."""
        self._write_manifest(self._read_manifest(), metadata)

    def load_metadata(self) -> dict[str, Any]:
        """Return store-level metadata, or an empty mapping when none is recorded."""
        return self._read_metadata()

    def load_layer(self, name: str, verify_checksum: bool = True) -> np.ndarray:
        """Load a persisted ``.npy`` layer and optionally verify its SHA-256 checksum."""
        entries = self._read_manifest()
        if name not in entries:
            raise KeyError(f"Layer {name!r} not found in manifest at {self.manifest_path}")
        entry = entries[name]
        target_path = self.root_dir / entry.filename
        if verify_checksum:
            actual_sha = _sha256_file(target_path)
            if actual_sha != entry.sha256:
                raise ValueError(
                    f"Checksum mismatch for layer {name!r}: "
                    f"expected {entry.sha256}, got {actual_sha}"
                )
        return np.load(target_path, allow_pickle=False)

    def list_layers(self) -> dict[str, LayerManifestEntry]:
        """Return all layer entries currently recorded in ``manifest.json``."""
        return self._read_manifest()


class RawGeoStore:
    """Repository for normalized GeoPackage, GeoTIFF, and manifest under ``data/raw/<slug>/``."""

    def __init__(self, raw_root: Path | str, slug: str) -> None:
        self.root_dir = Path(raw_root) / slug
        self.gpkg_path = self.root_dir / "environment.gpkg"
        self.manifest_path = self.root_dir / MANIFEST_FILENAME

    def write_vector_layer(self, layer: VectorLayer) -> Path:
        """Write a ``VectorLayer`` (EPSG:32636) into ``environment.gpkg``."""
        if layer.crs_epsg != UTM36N_EPSG:
            raise ValueError(f"Expected EPSG:{UTM36N_EPSG}, got {layer.crs_epsg}")
        self.root_dir.mkdir(parents=True, exist_ok=True)
        gdf = layer.gdf
        if gdf.crs is None:
            gdf = gdf.set_crs(epsg=UTM36N_EPSG)
        elif gdf.crs.to_epsg() != UTM36N_EPSG:
            raise ValueError(f"GeoDataFrame CRS must be EPSG:{UTM36N_EPSG}")
        gdf.to_file(self.gpkg_path, layer=layer.layer_name, driver="GPKG")
        return self.gpkg_path

    def read_vector_layer(self, layer_name: str) -> VectorLayer:
        """Read a ``VectorLayer`` from ``environment.gpkg`` and verify EPSG:32636."""
        gdf = gpd.read_file(self.gpkg_path, layer=layer_name)
        return VectorLayer(gdf=gdf, layer_name=layer_name, crs_epsg=UTM36N_EPSG)

    def write_raster_layer(self, source_name: str, layer: RasterLayer) -> Path:
        """Write a ``RasterLayer`` (EPSG:32636) to ``<source_name>/<band_name>.tif``."""
        if layer.crs_epsg != UTM36N_EPSG:
            raise ValueError(f"Expected EPSG:{UTM36N_EPSG}, got {layer.crs_epsg}")
        out_path = self.root_dir / source_name / f"{layer.band_name}.tif"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        height, width = layer.data.shape
        with rasterio.open(
            out_path,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype=layer.data.dtype,
            crs=f"EPSG:{UTM36N_EPSG}",
            transform=layer.transform,
            nodata=layer.nodata,
        ) as dst:
            dst.write(layer.data, 1)
        return out_path

    def read_raster_layer(self, source_name: str, band_name: str) -> RasterLayer:
        """Read a ``RasterLayer`` from ``<source_name>/<band_name>.tif``."""
        in_path = self.root_dir / source_name / f"{band_name}.tif"
        with rasterio.open(in_path) as src:
            epsg = src.crs.to_epsg() if src.crs is not None else None
            if epsg != UTM36N_EPSG:
                raise ValueError(f"Expected EPSG:{UTM36N_EPSG}, got {epsg}")
            data = src.read(1)
            return RasterLayer(
                data=data,
                transform=src.transform,
                band_name=band_name,
                crs_epsg=UTM36N_EPSG,
                nodata=src.nodata,
            )

    def read_manifest(self) -> dict[str, dict[str, Any]]:
        """Read ``data/raw/<slug>/manifest.json`` keyed by ``source_name``."""
        if not self.manifest_path.exists():
            return {}
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def update_manifest(self, run: SourceRun) -> Path:
        """Atomically update ``manifest.json`` for ``run.source_name``."""
        self.root_dir.mkdir(parents=True, exist_ok=True)
        manifest = self.read_manifest()
        manifest[run.source_name] = {
            "source_name": run.source_name,
            "raw_path": str(run.raw_path),
            "raw_sha256": run.raw_sha256,
            "bbox": list(run.bbox),
            "crs_epsg": run.crs_epsg,
            "row_counts": run.row_counts,
            "artifacts": run.artifacts,
            "completed_at": run.completed_at.isoformat(),
            "version_tag": run.version_tag,
        }
        tmp_path = self.manifest_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        tmp_path.replace(self.manifest_path)
        return self.manifest_path
