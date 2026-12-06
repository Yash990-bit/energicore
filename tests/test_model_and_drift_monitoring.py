"""Tests for model monitoring, data drift detection, forecast reliability, and deployment config."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energicore.observability.config import load_deployment_profile
from energicore.observability.data_drift import compute_psi, detect_feature_drift
from energicore.observability.forecast_monitoring import assess_forecast_reliability
from energicore.observability.model_monitoring import (
    monitor_model_performance,
    summarize_prediction_distribution,
)
from energicore.uncertainty.schemas import CalibrationArtifact


def _make_forecasts_df(n: int = 60, error: float = 100.0) -> pd.DataFrame:
    y_true = np.linspace(1000.0, 2000.0, n)
    y_pred = y_true + error
    return pd.DataFrame(
        {
            "actual_demand": y_true,
            "predicted_demand": y_pred,
        }
    )


def _make_calibration_artifact(model: str = "lightgbm_direct", count: int = 219) -> CalibrationArtifact:
    return CalibrationArtifact(
        model_name=model,
        model_version="0.6.0",
        target_unit="kWh",
        calibration_method="split_conformal",
        quantile_method="finite_sample",
        calibration_split="validation",
        calibration_start="2013-05-01T00:00:00Z",
        calibration_end="2013-12-31T23:00:00Z",
        calibration_origins=count,
        horizon=24,
        min_samples_per_horizon=30,
        coverage_levels=[0.90],
        quantiles_by_coverage={"0.90": {str(h): 10.0 for h in range(1, 25)}},
        sample_counts_by_horizon={str(h): count for h in range(1, 25)},
        created_at="2026-12-06T00:00:00Z",
    )


def test_summarize_prediction_distribution_basic() -> None:
    stats = summarize_prediction_distribution(np.array([10.0, 20.0, 30.0, 40.0]))
    assert stats["n_samples"] == 4
    assert stats["mean"] == pytest.approx(25.0)
    assert stats["min"] == pytest.approx(10.0)
    assert stats["max"] == pytest.approx(40.0)


def test_monitor_model_performance_statuses() -> None:
    healthy_df = _make_forecasts_df(n=60, error=50.0)
    healthy = monitor_model_performance(
        healthy_df,
        baseline_mae=100.0,
        baseline_wape_pct=5.0,
        min_samples=30,
    )
    assert healthy["status"] == "HEALTHY"

    warning_df = _make_forecasts_df(n=60, error=120.0)
    warning = monitor_model_performance(
        warning_df,
        baseline_mae=120.0,
        baseline_wape_pct=10.0,
        bias_warning_pct=5.0,
        min_samples=30,
    )
    assert warning["status"] == "WARNING"

    degraded_df = _make_forecasts_df(n=60, error=300.0)
    degraded = monitor_model_performance(
        degraded_df,
        baseline_mae=100.0,
        baseline_wape_pct=5.0,
        mae_multiplier=1.50,
        wape_multiplier=1.50,
        min_samples=30,
    )
    assert degraded["status"] == "DEGRADED"

    small_df = _make_forecasts_df(n=10, error=50.0)
    insufficient = monitor_model_performance(
        small_df,
        baseline_mae=100.0,
        baseline_wape_pct=5.0,
        min_samples=30,
    )
    assert insufficient["status"] == "INSUFFICIENT_DATA"


def test_compute_psi_and_detect_feature_drift() -> None:
    rng = np.random.default_rng(42)
    ref = pd.DataFrame(
        {
            "demand": rng.normal(1000.0, 50.0, size=200),
            "constant": np.ones(200),
        }
    )
    same = pd.DataFrame(
        {
            "demand": rng.normal(1000.0, 50.0, size=200),
            "constant": np.ones(200),
        }
    )
    shifted = pd.DataFrame(
        {
            "demand": rng.normal(1500.0, 50.0, size=200),
            "constant": np.ones(200),
        }
    )

    psi_same = compute_psi(ref["demand"].to_numpy(), same["demand"].to_numpy())
    assert psi_same is not None and psi_same < 0.10

    no_drift = detect_feature_drift(ref, same, columns=["demand"], min_samples=30)
    assert no_drift["overall_status"] == "NO_DRIFT"

    drifted = detect_feature_drift(ref, shifted, columns=["demand"], min_samples=30)
    assert drifted["overall_status"] == "DRIFT_DETECTED"

    constant = detect_feature_drift(ref, same, columns=["constant"], min_samples=30)
    assert constant["features"]["constant"]["status"] == "CONSTANT_REFERENCE"

    insufficient = detect_feature_drift(
        ref.iloc[:10],
        same.iloc[:10],
        columns=["demand"],
        min_samples=30,
    )
    assert insufficient["features"]["demand"]["status"] == "INSUFFICIENT_DATA"


def test_assess_forecast_reliability_statuses() -> None:
    artifact = _make_calibration_artifact("lightgbm_direct", count=219)

    healthy = assess_forecast_reliability(
        artifact,
        uncertainty_eval_result={
            "overall_by_coverage": {
                "0.90": {
                    "picp": 0.90,
                    "calibration_error": 0.00,
                    "mpiw": 20.0,
                    "interval_score": 25.0,
                }
            }
        },
        nominal_coverage=0.90,
        max_coverage_error_warning=0.10,
        max_coverage_error_degraded=0.20,
        min_samples=30,
    )
    assert healthy["status"] == "HEALTHY"

    warning = assess_forecast_reliability(
        artifact,
        uncertainty_eval_result={
            "overall_by_coverage": {
                "0.90": {
                    "picp": 0.78,
                    "calibration_error": 0.12,
                    "mpiw": 20.0,
                    "interval_score": 35.0,
                }
            }
        },
        nominal_coverage=0.90,
        max_coverage_error_warning=0.10,
        max_coverage_error_degraded=0.20,
        min_samples=30,
    )
    assert warning["status"] == "WARNING"

    degraded = assess_forecast_reliability(
        artifact,
        uncertainty_eval_result={
            "overall_by_coverage": {
                "0.90": {
                    "picp": 0.65,
                    "calibration_error": 0.25,
                    "mpiw": 20.0,
                    "interval_score": 55.0,
                }
            }
        },
        nominal_coverage=0.90,
        max_coverage_error_warning=0.10,
        max_coverage_error_degraded=0.20,
        min_samples=30,
    )
    assert degraded["status"] == "DEGRADED"

    missing = assess_forecast_reliability(None)
    assert missing["status"] == "UNAVAILABLE"


def test_load_deployment_profile_validates_environment() -> None:
    dev = load_deployment_profile("development")
    assert dev.environment == "development"

    prod = load_deployment_profile("production")
    assert prod.environment == "production"

    with pytest.raises((ValueError, KeyError)):
        load_deployment_profile("nonexistent_env")
