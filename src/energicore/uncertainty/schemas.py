"""Validated schemas and configuration loader for Phase 5 uncertainty quantification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from energicore.config.settings import get_project_root


@dataclass(frozen=True)
class UncertaintyConfig:
    """Validated Phase 5 uncertainty configuration."""

    enabled: bool
    primary_method: str
    quantile_method: str
    nonnegative_bounds: bool
    horizon: int
    coverage_levels: tuple[float, ...]
    default_coverage_level: float
    calibration_strategy: str
    min_samples_per_horizon: int
    risk_enabled: bool
    risk_width_quantiles: tuple[float, float, float]
    calibration_dir: Path
    reports_dir: Path


def load_uncertainty_config(
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
) -> UncertaintyConfig:
    """Load and validate configs/uncertainty_config.yaml."""
    root = Path(project_root).resolve() if project_root else get_project_root()
    cfg_file = Path(config_path) if config_path else root / "configs" / "uncertainty_config.yaml"
    if not cfg_file.is_absolute():
        cfg_file = (root / cfg_file).resolve()
    if not cfg_file.exists():
        raise FileNotFoundError(f"Uncertainty config not found: {cfg_file}")

    raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))["uncertainty"]
    covs = tuple(float(c) for c in raw["prediction"]["coverage_levels"])
    if not covs or any(not (0.0 < c < 1.0) for c in covs):
        raise ValueError(f"All coverage_levels must be strictly in (0, 1), got {covs}.")
    default_cov = float(raw["prediction"]["default_coverage_level"])
    if default_cov not in covs:
        raise ValueError(
            f"default_coverage_level={default_cov} must be one of coverage_levels={covs}."
        )
    horizon = int(raw["prediction"]["horizon"])
    if horizon < 1 or horizon > 168:
        raise ValueError(f"Invalid uncertainty horizon={horizon}.")

    min_samples = int(raw["calibration"]["min_samples_per_horizon"])
    if min_samples < 1:
        raise ValueError("min_samples_per_horizon must be >= 1.")

    wq = raw["risk"]["width_quantiles"]
    q_tuple = (float(wq["moderate"]), float(wq["high"]), float(wq["critical"]))
    if not (0.0 < q_tuple[0] <= q_tuple[1] <= q_tuple[2] < 1.0):
        raise ValueError(f"Invalid risk.width_quantiles order: {q_tuple}")

    return UncertaintyConfig(
        enabled=bool(raw["enabled"]),
        primary_method=str(raw["method"]["primary"]),
        quantile_method=str(raw["method"]["quantile_method"]),
        nonnegative_bounds=bool(raw["method"]["nonnegative_bounds"]),
        horizon=horizon,
        coverage_levels=covs,
        default_coverage_level=default_cov,
        calibration_strategy=str(raw["calibration"]["strategy"]),
        min_samples_per_horizon=min_samples,
        risk_enabled=bool(raw["risk"]["enabled"]),
        risk_width_quantiles=q_tuple,
        calibration_dir=(root / raw["paths"]["calibration_dir"]).resolve(),
        reports_dir=(root / raw["paths"]["reports_dir"]).resolve(),
    )


@dataclass(frozen=True)
class CalibrationArtifact:
    """Persisted horizon-specific split-conformal calibration quantiles for one model."""

    model_name: str
    model_version: str
    target_unit: str
    calibration_method: str
    quantile_method: str
    calibration_split: str
    calibration_start: str
    calibration_end: str
    calibration_origins: int
    horizon: int
    min_samples_per_horizon: int
    coverage_levels: list[float]
    # Mapping: str(coverage) -> {str(h): float(q_h)}
    quantiles_by_coverage: dict[str, dict[str, float]]
    # Mapping: str(h) -> int(n_samples)
    sample_counts_by_horizon: dict[str, int]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CalibrationArtifact":
        return cls(**data)
