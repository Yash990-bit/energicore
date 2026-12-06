"""Run Phase 6 model monitoring, data drift, forecast reliability, and deployment checks."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from energicore.observability.config import (
    load_deployment_profile,
    load_monitoring_config,
    load_observability_config,
)
from energicore.observability.data_drift import detect_feature_drift
from energicore.observability.forecast_monitoring import assess_forecast_reliability
from energicore.observability.health import check_detailed_health
from energicore.observability.model_monitoring import monitor_model_performance
from energicore.uncertainty.calibration import load_calibration_artifact


def main() -> int:
    mon_cfg = load_monitoring_config(project_root=PROJECT_ROOT)
    obs_cfg = load_observability_config(project_root=PROJECT_ROOT)
    reports_dir = PROJECT_ROOT / mon_cfg["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "hourly_aggregate_total.parquet")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    splits = json.loads((PROJECT_ROOT / "data" / "processed" / "split_metadata.json").read_text(encoding="utf-8"))

    comp_df = pd.read_csv(PROJECT_ROOT / "reports" / "model_comparison" / "model_comparison.csv")
    test_fc = pd.read_parquet(PROJECT_ROOT / "data" / "predictions" / "test_forecasts.parquet")
    u_eval = json.loads((PROJECT_ROOT / "reports" / "uncertainty" / "uncertainty_evaluation.json").read_text(encoding="utf-8"))

    train_df = df[df["timestamp"] <= pd.Timestamp(splits["train"]["end"])].copy()
    val_df = df[(df["timestamp"] >= pd.Timestamp(splits["validation"]["start"])) & (df["timestamp"] <= pd.Timestamp(splits["validation"]["end"]))].copy()
    test_df = df[df["timestamp"] >= pd.Timestamp(splits["test"]["start"])].copy()

    generated_at = datetime.now(timezone.utc).isoformat()
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        git_commit = "unknown"

    # 1. Model Monitoring (Test forecasts vs Validation baselines)
    mm_cfg = mon_cfg["model_monitoring"]
    model_monitoring: dict[str, Any] = {}
    for model_name in ["lightgbm_direct", "timesfm_2p5_200m", "seasonal_naive_24h"]:
        val_row = comp_df[(comp_df["model_name"] == model_name) & (comp_df["split"] == "validation")].iloc[0]
        sub_test = test_fc[test_fc["model_name"] == model_name]
        model_monitoring[model_name] = monitor_model_performance(
            recent_forecasts_df=sub_test,
            baseline_mae=float(val_row["mae"]),
            baseline_wape_pct=float(val_row["wape_pct"]),
            mae_multiplier=float(mm_cfg["mae_degradation_multiplier"]),
            wape_multiplier=float(mm_cfg["wape_degradation_multiplier"]),
            bias_warning_pct=float(mm_cfg["bias_warning_pct_of_mean"]),
            min_samples=int(mon_cfg["minimum_samples"]),
        )
    (reports_dir / "model_monitoring_summary.json").write_text(
        json.dumps({"generated_at": generated_at, "git_commit": git_commit, "models": model_monitoring}, indent=2),
        encoding="utf-8",
    )

    # 2. Data Drift Evaluation (Validation vs Train, Test vs Train)
    dd_cfg = mon_cfg["data_drift"]
    drift_summary = {
        "generated_at": generated_at,
        "git_commit": git_commit,
        "reference_split": "train",
        "validation_vs_train": detect_feature_drift(
            train_df,
            val_df,
            columns=["total_consumption", "active_consumer_count"],
            psi_bins=int(dd_cfg["psi_bins"]),
            psi_warning_threshold=float(dd_cfg["psi_warning_threshold"]),
            psi_drift_threshold=float(dd_cfg["psi_drift_threshold"]),
            ks_alpha=float(dd_cfg["ks_alpha"]),
            min_samples=int(mon_cfg["minimum_samples"]),
        ),
        "test_vs_train": detect_feature_drift(
            train_df,
            test_df,
            columns=["total_consumption", "active_consumer_count"],
            psi_bins=int(dd_cfg["psi_bins"]),
            psi_warning_threshold=float(dd_cfg["psi_warning_threshold"]),
            psi_drift_threshold=float(dd_cfg["psi_drift_threshold"]),
            ks_alpha=float(dd_cfg["ks_alpha"]),
            min_samples=int(mon_cfg["minimum_samples"]),
        ),
    }
    (reports_dir / "drift_evaluation.json").write_text(
        json.dumps(drift_summary, indent=2), encoding="utf-8"
    )

    # 3. Forecast Reliability Monitoring
    fr_cfg = mon_cfg["forecast_reliability"]
    cal_dir = PROJECT_ROOT / "models" / "metadata" / "uncertainty"
    reliability: dict[str, Any] = {}
    for model_name in ["lightgbm_direct", "timesfm_2p5_200m", "seasonal_naive_24h"]:
        art = load_calibration_artifact(model_name, cal_dir)
        reliability[model_name] = assess_forecast_reliability(
            artifact=art,
            uncertainty_eval_result=u_eval["models"][model_name],
            nominal_coverage=float(fr_cfg["nominal_coverage"]),
            max_coverage_error_warning=float(fr_cfg["max_coverage_error_warning"]),
            max_coverage_error_degraded=float(fr_cfg["max_coverage_error_degraded"]),
            min_samples=int(mon_cfg["minimum_samples"]),
        )
    (reports_dir / "reliability_summary.json").write_text(
        json.dumps({"generated_at": generated_at, "git_commit": git_commit, "models": reliability}, indent=2),
        encoding="utf-8",
    )

    # 4. Deployment & Observability Validation
    profiles = {
        env: load_deployment_profile(environment=env, project_root=PROJECT_ROOT).__dict__
        for env in ["development", "testing", "production"]
    }
    dep_val = {
        "generated_at": generated_at,
        "dockerfile_exists": (PROJECT_ROOT / "Dockerfile").exists(),
        "docker_compose_exists": (PROJECT_ROOT / "docker-compose.yml").exists(),
        "prometheus_config_exists": (PROJECT_ROOT / "monitoring" / "prometheus" / "prometheus.yml").exists(),
        "grafana_dashboard_exists": (PROJECT_ROOT / "monitoring" / "grafana" / "dashboards" / "energicore_overview.json").exists(),
        "profiles": profiles,
        "health": check_detailed_health(PROJECT_ROOT),
    }
    (reports_dir / "deployment_validation.json").write_text(
        json.dumps(dep_val, indent=2), encoding="utf-8"
    )

    obs_audit = {
        "generated_at": generated_at,
        "git_commit": git_commit,
        "observability_config": {
            "service_name": obs_cfg.service_name,
            "service_version": obs_cfg.service_version,
            "tracing_enabled": obs_cfg.tracing_enabled,
            "metrics_enabled": obs_cfg.metrics_enabled,
            "log_format": obs_cfg.log_format,
        },
        "model_monitoring_statuses": {k: v["status"] for k, v in model_monitoring.items()},
        "drift_test_vs_train": drift_summary["test_vs_train"]["overall_status"],
        "reliability_statuses": {k: v["status"] for k, v in reliability.items()},
    }
    (reports_dir / "observability_audit.json").write_text(
        json.dumps(obs_audit, indent=2), encoding="utf-8"
    )

    print("Model Monitoring:", {k: v["status"] for k, v in model_monitoring.items()})
    print("Drift (test vs train):", drift_summary["test_vs_train"]["overall_status"])
    print("Forecast Reliability:", {k: v["status"] for k, v in reliability.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
