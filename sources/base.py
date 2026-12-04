"""Template Method ``DataSource`` base class and ``SourceRun`` manifest record."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, final

from core.entities import CanonicalProduct
from utils.crs import UTM36N_EPSG

if TYPE_CHECKING:
    from core.config import FetchPolicy
    from core.geo import BoundingBox


@dataclass
class SourceRun:
    """Immutable-style record describing one completed ``DataSource.ingest()`` run."""

    source_name: str
    raw_path: Path
    raw_sha256: str
    bbox: tuple[float, float, float, float]
    crs_epsg: int = UTM36N_EPSG
    row_counts: dict[str, int] = field(default_factory=dict)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    completed_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    version_tag: str = ""

    @classmethod
    def _sha256(cls, path: Path) -> str:
        """Compute streaming SHA-256 hex digest of ``path``."""
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @classmethod
    def from_raw(
        cls,
        source_name: str,
        raw_path: Path,
        bbox: tuple[float, float, float, float],
        crs_epsg: int = UTM36N_EPSG,
        row_counts: dict[str, int] | None = None,
        artifacts: list[dict[str, Any]] | None = None,
        version_tag: str = "",
    ) -> SourceRun:
        """Construct a ``SourceRun`` with streaming SHA-256 computed from ``raw_path``."""
        return cls(
            source_name=source_name,
            raw_path=raw_path,
            raw_sha256=cls._sha256(raw_path),
            bbox=bbox,
            crs_epsg=crs_epsg,
            row_counts=row_counts or {},
            artifacts=artifacts or [],
            version_tag=version_tag,
        )


class DataSource(ABC):
    """Abstract base for all external data sources using the Template Method pattern.

    Subclasses set ``name: str`` and implement the five abstract steps called in
    fixed order by ``ingest()``:
      1. ``acquire(bbox, force=force)``
      2. ``validate_raw(raw_path)``
      3. ``normalize(raw_path, bbox)``
      4. ``persist_raw(products, bbox)``
      5. ``write_manifest(raw_path, products, bbox)``
    """

    name: str

    def __init__(self, fetch_policy: FetchPolicy | None = None) -> None:
        from core.config import FetchPolicy as _FetchPolicy

        self.fetch_policy: FetchPolicy = fetch_policy or _FetchPolicy()

    @final
    def ingest(self, bbox: BoundingBox, *, force: bool = False) -> SourceRun:
        """Execute the five-step ETL pipeline in guaranteed order."""
        raw_path = self.acquire(bbox, force=force)
        self.validate_raw(raw_path)
        products = self.normalize(raw_path, bbox)
        self.persist_raw(products, bbox)
        return self.write_manifest(raw_path, products, bbox)

    @abstractmethod
    def acquire(self, bbox: BoundingBox, *, force: bool = False) -> Path:
        """Download or stage raw bytes into ``data/raw/<slug>/<source>/``."""

    @abstractmethod
    def validate_raw(self, raw_path: Path) -> None:
        """Validate raw artifact integrity before normalization."""

    @abstractmethod
    def normalize(self, raw_path: Path, bbox: BoundingBox) -> list[CanonicalProduct]:
        """Convert raw data into canonical ``EPSG:32636`` products."""

    @abstractmethod
    def persist_raw(self, products: list[CanonicalProduct], bbox: BoundingBox) -> None:
        """Persist normalized GeoPackage/GeoTIFF outputs into ``data/raw/<slug>/``."""

    @abstractmethod
    def write_manifest(
        self,
        raw_path: Path,
        products: list[CanonicalProduct],
        bbox: BoundingBox,
    ) -> SourceRun:
        """Update ``data/raw/<slug>/manifest.json`` for this source."""
