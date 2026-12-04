"""Typed YAML configuration loader for EV siting & sizing."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class StudyAreaConfig(BaseModel):
    """Geographic study area in ``[min_lon, min_lat, max_lon, max_lat]`` order."""

    bbox: tuple[float, float, float, float]
    slug: str = Field(min_length=1)
    target_crs_epsg: int = 32636

    @field_validator("bbox")
    @classmethod
    def validate_bbox(
        cls, bbox: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        west, south, east, north = bbox
        if not (-180.0 <= west <= 180.0 and -180.0 <= east <= 180.0):
            raise ValueError("bbox longitude values must be between -180 and 180")
        if not (-90.0 <= south <= 90.0 and -90.0 <= north <= 90.0):
            raise ValueError("bbox latitude values must be between -90 and 90")
        if west >= east:
            raise ValueError("bbox must use min_lon before max_lon")
        if south >= north:
            raise ValueError("bbox must use min_lat before max_lat")
        if west < south and east < north:
            raise ValueError(
                "bbox appears to have latitude/longitude swapped; expected "
                "[min_lon, min_lat, max_lon, max_lat]"
            )
        return bbox

    @model_validator(mode="after")
    def validate_crs(self) -> StudyAreaConfig:
        if self.target_crs_epsg != 32636:
            raise ValueError("target_crs_epsg must be EPSG:32636 (UTM 36N)")
        return self


class GridConfig(BaseModel):
    """Discretized grid dimensions."""

    rows: int = Field(default=25, gt=0)
    cols: int = Field(default=25, gt=0)


class ChargerTierConfig(BaseModel):
    """Physical and economic specification for a single charger tier."""

    name: str = Field(min_length=1)
    power_kw: float = Field(gt=0.0)
    catchment_radius_m: float = Field(gt=0.0)
    hardware_capex: float = Field(ge=0.0)
    site_prep_capex: float = Field(ge=0.0)
    grid_upgrade_capex: float = Field(ge=0.0)


class TiersConfig(BaseModel):
    """Dual-tier charger catalog (Level 2 AC vs. DC Fast)."""

    tier_1_ac: ChargerTierConfig
    tier_2_dc: ChargerTierConfig


class CapexConfig(BaseModel):
    """Budget and grid-connection CAPEX parameters."""

    total_budget: float = Field(gt=0.0)
    trenching_cost_per_m: float = Field(ge=0.0)


class RewardWeightsConfig(BaseModel):
    """Multi-objective RL reward coefficients."""

    demand_coverage: float = Field(ge=0.0)
    capex_penalty: float = Field(ge=0.0)
    overlap_penalty: float = Field(ge=0.0)


class PathsConfig(BaseModel):
    """On-disk directories for raw, processed, and artifact outputs."""

    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    artifacts_dir: Path = Path("artifacts")


class FetchPolicy(BaseModel):
    """Shared network-fetch safeguards."""

    retries: int = Field(default=3, ge=0)
    backoff_seconds: float = Field(default=1.0, gt=0.0)
    rate_limit_per_second: float = Field(default=1.0, gt=0.0)


class OpenChargeMapConfig(BaseModel):
    """OpenChargeMap API query options."""

    max_results: int = Field(default=500, gt=0, le=500)


class EnvConfig(BaseModel):
    """Validated top-level environment configuration loaded from YAML."""

    model_config = {"extra": "forbid"}

    seed: int = 42
    study_area: StudyAreaConfig
    grid: GridConfig = GridConfig()
    tiers: TiersConfig
    capex: CapexConfig
    reward_weights: RewardWeightsConfig
    paths: PathsConfig = PathsConfig()
    fetch_policy: FetchPolicy = FetchPolicy()
    openchargemap: OpenChargeMapConfig = OpenChargeMapConfig()


def load_config(path: Path | str) -> EnvConfig:
    """Load and validate an ``EnvConfig`` from a YAML file."""
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration must contain a YAML mapping: {config_path}")
    return EnvConfig.model_validate(raw)
