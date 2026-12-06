"""Liveness, readiness, and detailed operational health checks (no secret/path leaks)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def check_liveness() -> dict[str, str]:
    """Liveness check confirming the Python API process is responsive."""
    return {"status": "alive", "service": "energicore-api"}


def check_readiness(project_root: Path) -> tuple[bool, dict[str, Any]]:
    """Readiness check verifying required configs, dataset, and model artifacts exist."""
    checks = {
        "forecasting_config": (project_root / "configs" / "forecasting_config.yaml").exists(),
        "target_dataset": (project_root / "data" / "processed" / "hourly_aggregate_total.parquet").exists(),
        "split_metadata": (project_root / "data" / "processed" / "split_metadata.json").exists(),
        "lightgbm_model": (project_root / "models" / "trained" / "lightgbm" / "lightgbm_models.joblib").exists(),
    }
    ready = all(checks.values())
    return ready, {
        "status": "ready" if ready else "not_ready",
        "checks": checks,
    }


def check_detailed_health(project_root: Path) -> dict[str, Any]:
    """Detailed non-sensitive health report including optional weather and calibration status."""
    ready, readiness = check_readiness(project_root)

    cal_dir = project_root / "models" / "metadata" / "uncertainty"
    cal_count = len(list(cal_dir.glob("*_conformal.json"))) if cal_dir.exists() else 0

    weather_status = "unconfigured"
    w_cfg_path = project_root / "configs" / "weather_config.yaml"
    if w_cfg_path.exists():
        try:
            w_raw = yaml.safe_load(w_cfg_path.read_text(encoding="utf-8"))["weather"]
            loc = w_raw.get("location", {})
            if loc.get("latitude") is not None and loc.get("longitude") is not None:
                weather_status = "configured"
            else:
                weather_status = "unset_location_demand_only_fallback_active"
        except Exception:
            weather_status = "config_error_fallback_active"

    return {
        "status": "healthy" if ready else "degraded",
        "liveness": check_liveness(),
        "readiness": readiness,
        "uncertainty_calibration_artifacts": cal_count,
        "weather_provider_status": weather_status,
        "observability_config": (project_root / "configs" / "observability_config.yaml").exists(),
    }
