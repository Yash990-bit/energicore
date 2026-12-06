"""Configuration loading and validation for EnergiCore."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from energicore.utils.logging_config import VALID_LOG_LEVELS


def get_project_root() -> Path:
    """Resolve the project root directory relative to this module."""
    return Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    source_page: str
    download_url: str
    archive_filename: str
    extracted_filename: str
    license: str
    expected_consumers: int
    expected_frequency: str
    documented_unit: str
    delimiter: str
    decimal: str
    timestamp_column: str


@dataclass(frozen=True)
class PathsConfig:
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    reports_dir: Path
    figures_dir: Path
    data_quality_dir: Path
    dataset_summary_dir: Path


@dataclass(frozen=True)
class DownloadConfig:
    timeout_seconds: int
    chunk_size_bytes: int
    min_expected_bytes: int


@dataclass(frozen=True)
class IngestionConfig:
    timezone: str
    parse_dates: bool


@dataclass(frozen=True)
class OutlierDetectionConfig:
    enabled: bool
    iqr_multiplier: float
    rolling_window_steps: int
    rolling_z_threshold: float


@dataclass(frozen=True)
class CleaningConfig:
    missing_data_policy: str
    handle_infinities: str
    flag_leading_zeros: bool
    outlier_detection: OutlierDetectionConfig


@dataclass(frozen=True)
class AggregationConfig:
    target_frequency: str
    expected_obs_per_hour: int
    method: str
    output_unit: str
    min_obs_for_complete: int
    save_wide_format: bool
    output_format: str


@dataclass(frozen=True)
class SplittingConfig:
    train_ratio: float
    val_ratio: float
    test_ratio: float


@dataclass(frozen=True)
class LoggingConfig:
    level: str
    format: str


@dataclass(frozen=True)
class PipelineConfig:
    project_root: Path
    dataset: DatasetConfig
    paths: PathsConfig
    download: DownloadConfig
    ingestion: IngestionConfig
    cleaning: CleaningConfig
    aggregation: AggregationConfig
    splitting: SplittingConfig
    logging: LoggingConfig


def _resolve_path(project_root: Path, path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return (project_root / path).resolve()


def validate_config(cfg: PipelineConfig) -> None:
    """Validate configuration invariants before executing any pipeline stage."""
    if not cfg.dataset.download_url.startswith(("http://", "https://")):
        raise ValueError(f"Invalid download_url: {cfg.dataset.download_url}")
    if cfg.dataset.expected_consumers <= 0:
        raise ValueError("dataset.expected_consumers must be positive.")
    if cfg.download.timeout_seconds <= 0:
        raise ValueError("download.timeout_seconds must be positive.")
    if cfg.download.chunk_size_bytes <= 0:
        raise ValueError("download.chunk_size_bytes must be positive.")
    if cfg.download.min_expected_bytes < 0:
        raise ValueError("download.min_expected_bytes cannot be negative.")
    if cfg.aggregation.expected_obs_per_hour <= 0:
        raise ValueError("aggregation.expected_obs_per_hour must be positive.")
    if not (1 <= cfg.aggregation.min_obs_for_complete <= cfg.aggregation.expected_obs_per_hour):
        raise ValueError(
            "aggregation.min_obs_for_complete must be between 1 and expected_obs_per_hour."
        )
    if cfg.aggregation.method not in {"mean", "sum"}:
        raise ValueError(f"Unsupported aggregation.method: {cfg.aggregation.method}")
    if cfg.aggregation.output_format != "parquet":
        raise ValueError(f"Unsupported aggregation.output_format: {cfg.aggregation.output_format}")

    ratio_sum = cfg.splitting.train_ratio + cfg.splitting.val_ratio + cfg.splitting.test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {ratio_sum:.6f}."
        )
    for name, val in [
        ("train_ratio", cfg.splitting.train_ratio),
        ("val_ratio", cfg.splitting.val_ratio),
        ("test_ratio", cfg.splitting.test_ratio),
    ]:
        if not (0.0 < val < 1.0):
            raise ValueError(f"splitting.{name} must be strictly between 0 and 1, got {val}.")

    if cfg.logging.level.upper() not in VALID_LOG_LEVELS:
        raise ValueError(f"Invalid logging.level: {cfg.logging.level}")


def load_config(
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
) -> PipelineConfig:
    """Load and validate PipelineConfig from a YAML file."""
    root = Path(project_root).resolve() if project_root else get_project_root()
    cfg_file = Path(config_path) if config_path else root / "configs" / "data_config.yaml"
    if not cfg_file.is_absolute():
        cfg_file = (root / cfg_file).resolve()

    if not cfg_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_file}")

    with cfg_file.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)

    ds = raw["dataset"]
    paths_raw = raw["paths"]
    dl = raw["download"]
    ing = raw["ingestion"]
    cl = raw["cleaning"]
    od = cl["outlier_detection"]
    agg = raw["aggregation"]
    sp = raw["splitting"]
    lg = raw["logging"]

    cfg = PipelineConfig(
        project_root=root,
        dataset=DatasetConfig(
            name=ds["name"],
            source_page=ds["source_page"],
            download_url=ds["download_url"],
            archive_filename=ds["archive_filename"],
            extracted_filename=ds["extracted_filename"],
            license=ds["license"],
            expected_consumers=int(ds["expected_consumers"]),
            expected_frequency=ds["expected_frequency"],
            documented_unit=ds["documented_unit"],
            delimiter=ds["delimiter"],
            decimal=ds["decimal"],
            timestamp_column=ds["timestamp_column"],
        ),
        paths=PathsConfig(
            raw_dir=_resolve_path(root, paths_raw["raw_dir"]),
            interim_dir=_resolve_path(root, paths_raw["interim_dir"]),
            processed_dir=_resolve_path(root, paths_raw["processed_dir"]),
            reports_dir=_resolve_path(root, paths_raw["reports_dir"]),
            figures_dir=_resolve_path(root, paths_raw["figures_dir"]),
            data_quality_dir=_resolve_path(root, paths_raw["data_quality_dir"]),
            dataset_summary_dir=_resolve_path(root, paths_raw["dataset_summary_dir"]),
        ),
        download=DownloadConfig(
            timeout_seconds=int(dl["timeout_seconds"]),
            chunk_size_bytes=int(dl["chunk_size_bytes"]),
            min_expected_bytes=int(dl["min_expected_bytes"]),
        ),
        ingestion=IngestionConfig(
            timezone=ing["timezone"],
            parse_dates=bool(ing["parse_dates"]),
        ),
        cleaning=CleaningConfig(
            missing_data_policy=cl["missing_data_policy"],
            handle_infinities=cl["handle_infinities"],
            flag_leading_zeros=bool(cl["flag_leading_zeros"]),
            outlier_detection=OutlierDetectionConfig(
                enabled=bool(od["enabled"]),
                iqr_multiplier=float(od["iqr_multiplier"]),
                rolling_window_steps=int(od["rolling_window_steps"]),
                rolling_z_threshold=float(od["rolling_z_threshold"]),
            ),
        ),
        aggregation=AggregationConfig(
            target_frequency=agg["target_frequency"],
            expected_obs_per_hour=int(agg["expected_obs_per_hour"]),
            method=agg["method"],
            output_unit=agg["output_unit"],
            min_obs_for_complete=int(agg["min_obs_for_complete"]),
            save_wide_format=bool(agg["save_wide_format"]),
            output_format=agg["output_format"],
        ),
        splitting=SplittingConfig(
            train_ratio=float(sp["train_ratio"]),
            val_ratio=float(sp["val_ratio"]),
            test_ratio=float(sp["test_ratio"]),
        ),
        logging=LoggingConfig(
            level=lg["level"],
            format=lg["format"],
        ),
    )

    validate_config(cfg)
    return cfg
