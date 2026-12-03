"""Deterministic ``.npy`` and ``manifest.json`` tensor store for grid layers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from utils.crs import UTM36N_EPSG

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
        }

    def _write_manifest(self, entries: dict[str, LayerManifestEntry]) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        serializable = {
            name: {**asdict(entry), "shape": list(entry.shape)}
            for name, entry in sorted(entries.items())
        }
        self.manifest_path.write_text(
            json.dumps(serializable, indent=2, sort_keys=True) + "\n",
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
