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


class FusionConfig(BaseModel):
    """Weights and thresholds for normalized spatial tensor fusion."""

    model_config = {"extra": "forbid"}

    w_pop: float = Field(default=0.45, ge=0.0)
    w_poi: float = Field(default=0.35, ge=0.0)
    w_road: float = Field(default=0.20, ge=0.0)
    demand_scale_factor: float = Field(default=100.0, ge=0.0)
    poi_category_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "shopping": 1.0,
            "automotive": 1.0,
            "health_and_medical": 1.0,
            "education": 1.0,
            "food_and_drink": 0.6,
            "lodging": 0.6,
            "arts_and_entertainment": 0.6,
            "business_and_professional_services": 0.6,
            "retail": 0.3,
        }
    )
    poi_default_weight: float = Field(default=0.3, ge=0.0)
    poi_default_confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    road_class_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "motorway": 1.0,
            "trunk": 1.0,
            "primary": 0.7,
            "secondary": 0.7,
            "tertiary": 0.4,
            "unclassified": 0.25,
            "residential": 0.15,
            "living_street": 0.15,
            "service": 0.15,
            "unknown": 0.2,
            "": 0.2,
            "pedestrian": 0.0,
            "footway": 0.0,
            "steps": 0.0,
            "path": 0.0,
            "track": 0.0,
            "cycleway": 0.0,
            "bridleway": 0.0,
            "rail": 0.0,
        }
    )
    road_default_weight: float = Field(default=0.2, ge=0.0)
    max_building_ratio: float = Field(default=0.85, ge=0.0, le=1.0)
    max_exclusion_ratio: float = Field(default=0.50, ge=0.0, le=1.0)
    max_substation_dist_m: float = Field(default=5000.0, gt=0.0)
    base_cost_t1: float | None = Field(default=None, gt=0.0)
    base_cost_t2: float | None = Field(default=None, gt=0.0)
    alpha_site: float = Field(default=0.50, ge=0.0)
    beta_grid_t1: float | None = Field(default=None, ge=0.0)
    beta_grid_t2: float | None = Field(default=None, ge=0.0)
    beta_grid_fallback_rate: float = Field(default=0.0003, ge=0.0)
    eta_t1: float = Field(default=0.35, ge=0.0, lt=1.0)
    eta_t2: float = Field(default=0.65, ge=0.0, lt=1.0)
    lambda_t1_m: float = Field(default=400.0, gt=0.0)
    lambda_t2_m: float = Field(default=1000.0, gt=0.0)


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


class TrainingConfig(BaseModel):
    """DQN schedule, validation seeds, and diagnostic plot settings."""

    model_config = {"extra": "forbid"}

    epsilon_start: float = Field(default=1.0, ge=0.0, le=1.0)
    epsilon_end: float = Field(default=0.05, ge=0.0, le=1.0)
    epsilon_decay_episodes: int = Field(default=550, ge=500, le=600)
    validation_seeds: tuple[int, ...] = (
        2026,
        2027,
        2028,
        2029,
        2030,
        2031,
    )
    plot_eval_stride: int = Field(default=50, gt=0)
    plot_eval_ema_span: int = Field(default=4, gt=0)

    @model_validator(mode="after")
    def validate_schedule(self) -> TrainingConfig:
        if self.epsilon_end > self.epsilon_start:
            raise ValueError("epsilon_end must be <= epsilon_start")
        if not self.validation_seeds:
            raise ValueError("training.validation_seeds must not be empty")
        if len(set(self.validation_seeds)) != len(self.validation_seeds):
            raise ValueError("training.validation_seeds must be unique")
        return self


class EnvConfig(BaseModel):
    """Validated top-level environment configuration loaded from YAML."""

    model_config = {"extra": "forbid"}

    seed: int = 42
    study_area: StudyAreaConfig
    grid: GridConfig = GridConfig()
    max_chargers_per_cell: int = Field(default=4, gt=0)
    max_steps: int = Field(default=50, gt=0)
    tiers: TiersConfig
    capex: CapexConfig
    reward_weights: RewardWeightsConfig
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    paths: PathsConfig = PathsConfig()
    fetch_policy: FetchPolicy = FetchPolicy()
    openchargemap: OpenChargeMapConfig = OpenChargeMapConfig()
    training: TrainingConfig = TrainingConfig()

    @property
    def initial_budget(self) -> float:
        """Return the canonical episode budget configured under ``capex``."""
        return self.capex.total_budget

    @property
    def w_demand(self) -> float:
        """Reward alias for the backward-compatible demand coverage key."""
        return self.reward_weights.demand_coverage

    @property
    def w_capex(self) -> float:
        """Reward alias for the backward-compatible CAPEX penalty key."""
        return self.reward_weights.capex_penalty

    @property
    def w_overlap(self) -> float:
        """Reward alias for the backward-compatible overlap penalty key."""
        return self.reward_weights.overlap_penalty


def load_config(path: Path | str) -> EnvConfig:
    """Load and validate an ``EnvConfig`` from a YAML file."""
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration must contain a YAML mapping: {config_path}")
    return EnvConfig.model_validate(raw)
