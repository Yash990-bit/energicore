"""Validated observability, monitoring, and deployment profile configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from energicore.config.settings import get_project_root
from energicore.utils.logging_config import VALID_LOG_LEVELS


@dataclass(frozen=True)
class ObservabilityConfig:
    enabled: bool
    service_name: str
    service_version: str
    environment: str
    tracing_enabled: bool
    tracing_exporter: str
    otlp_endpoint: str | None
    metrics_enabled: bool
    prometheus_enabled: bool
    log_format: str
    log_level: str
    redact_keys: tuple[str, ...]


@dataclass(frozen=True)
class DeploymentProfile:
    environment: str
    host: str
    port: int
    log_level: str
    otel_enabled: bool
    metrics_enabled: bool
    request_timeout_seconds: int
    subprocess_timeout_seconds: int


def load_deployment_profile(
    environment: str | None = None,
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
) -> DeploymentProfile:
    """Load and validate deployment profile for development, testing, or production."""
    root = Path(project_root).resolve() if project_root else get_project_root()
    cfg_file = Path(config_path) if config_path else root / "configs" / "deployment_config.yaml"
    if not cfg_file.is_absolute():
        cfg_file = (root / cfg_file).resolve()
    if not cfg_file.exists():
        raise FileNotFoundError(f"Deployment config not found: {cfg_file}")

    raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))["deployment"]
    env_name = environment or os.environ.get("ENERGICORE_ENV") or raw["default_environment"]
    profiles = raw["profiles"]
    if env_name not in profiles:
        raise ValueError(
            f"Unknown deployment environment {env_name!r}; expected one of {sorted(profiles.keys())}."
        )
    p = profiles[env_name]
    lvl = os.environ.get("ENERGICORE_LOG_LEVEL", str(p["log_level"])).upper()
    if lvl not in VALID_LOG_LEVELS:
        raise ValueError(f"Invalid log level {lvl!r}.")

    return DeploymentProfile(
        environment=env_name,
        host=str(p["host"]),
        port=int(p["port"]),
        log_level=lvl,
        otel_enabled=os.environ.get("ENERGICORE_OTEL_ENABLED", str(p["otel_enabled"])).lower() == "true",
        metrics_enabled=os.environ.get("ENERGICORE_METRICS_ENABLED", str(p["metrics_enabled"])).lower() == "true",
        request_timeout_seconds=int(p["request_timeout_seconds"]),
        subprocess_timeout_seconds=int(p["subprocess_timeout_seconds"]),
    )


def load_observability_config(
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
    environment: str | None = None,
) -> ObservabilityConfig:
    """Load and validate configs/observability_config.yaml with env overrides."""
    root = Path(project_root).resolve() if project_root else get_project_root()
    cfg_file = Path(config_path) if config_path else root / "configs" / "observability_config.yaml"
    if not cfg_file.is_absolute():
        cfg_file = (root / cfg_file).resolve()
    if not cfg_file.exists():
        raise FileNotFoundError(f"Observability config not found: {cfg_file}")

    raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))["observability"]
    env_name = environment or os.environ.get("ENERGICORE_ENV", "development")
    log_level = os.environ.get("ENERGICORE_LOG_LEVEL", str(raw["logging"]["level"])).upper()
    if log_level not in VALID_LOG_LEVELS:
        raise ValueError(f"Invalid logging level: {log_level}")

    exporter = str(raw["tracing"]["exporter"])
    if exporter not in {"none", "otlp"}:
        raise ValueError(f"Unsupported tracing exporter: {exporter!r}")

    return ObservabilityConfig(
        enabled=bool(raw["enabled"]),
        service_name=os.environ.get("OTEL_SERVICE_NAME", str(raw["service_name"])),
        service_version=str(raw["service_version"]),
        environment=env_name,
        tracing_enabled=os.environ.get("ENERGICORE_OTEL_ENABLED", str(raw["tracing"]["enabled"])).lower() == "true",
        tracing_exporter=exporter,
        otlp_endpoint=os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or raw["tracing"].get("otlp_endpoint"),
        metrics_enabled=os.environ.get("ENERGICORE_METRICS_ENABLED", str(raw["metrics"]["enabled"])).lower() == "true",
        prometheus_enabled=bool(raw["metrics"]["prometheus_enabled"]),
        log_format=str(raw["logging"]["format"]),
        log_level=log_level,
        redact_keys=tuple(str(k).lower() for k in raw["logging"]["redact_keys"]),
    )


def load_monitoring_config(
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load and validate configs/monitoring_config.yaml."""
    root = Path(project_root).resolve() if project_root else get_project_root()
    cfg_file = Path(config_path) if config_path else root / "configs" / "monitoring_config.yaml"
    if not cfg_file.is_absolute():
        cfg_file = (root / cfg_file).resolve()
    if not cfg_file.exists():
        raise FileNotFoundError(f"Monitoring config not found: {cfg_file}")

    raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))["monitoring"]
    if int(raw["minimum_samples"]) < 1:
        raise ValueError("monitoring.minimum_samples must be >= 1.")
    dd = raw["data_drift"]
    if int(dd["psi_bins"]) < 2:
        raise ValueError("monitoring.data_drift.psi_bins must be >= 2.")
    raw["_project_root"] = str(root)
    return raw
