"""Tests for uncertainty evaluation across horizons/regimes and risk assessment."""

from __future__ import annotations

import pandas as pd

from energicore.operations.peak_load import PeakRiskThresholds
from energicore.uncertainty.calibration import fit_horizon_conformal_calibration
from energicore.uncertainty.prediction_intervals import apply_conformal_intervals
from energicore.uncertainty.risk_assessment import (
    assess_forecast_uncertainty_risk,
    fit_uncertainty_risk_thresholds,
)
from energicore.uncertainty.uncertainty_evaluation import evaluate_model_uncertainty


def test_uncertainty_evaluation_and_risk_assessment() -> None:
    rows = []
    base = pd.Timestamp("2014-01-01 00:00:00")
    for o in range(40):
        origin = base + pd.Timedelta(hours=o * 24)
        for h in (1, 2):
            rows.append(
                {
                    "forecast_origin": origin,
                    "target_timestamp": origin + pd.Timedelta(hours=h),
                    "horizon": h,
                    "actual_demand": 100.0 + (o % 5) * 20.0,
                    "predicted_demand": 100.0,
                    "model_name": "lightgbm_direct",
                    "model_version": "lgb-4.7.0",
                    "target_unit": "kWh",
                }
            )
    cal_df = pd.DataFrame(rows[:40])
    test_df = pd.DataFrame(rows[40:])
    test_df["forecast_origin"] = test_df["forecast_origin"] + pd.Timedelta(days=100)
    test_df["target_timestamp"] = test_df["target_timestamp"] + pd.Timedelta(days=100)

    art = fit_horizon_conformal_calibration(
        cal_df, model_name="lightgbm_direct", coverage_levels=(0.80, 0.90), horizon=2, min_samples_per_horizon=10
    )
    th = PeakRiskThresholds(moderate=110.0, high=150.0, critical=200.0)
    ev = evaluate_model_uncertainty(
        test_df, art, coverage_levels=(0.80, 0.90), peak_thresholds=th, min_regime_samples=5
    )
    assert len(ev["horizon_by_coverage"]["0.90"]) == 2
    assert ev["regime_by_coverage"]["0.90"]["CRITICAL"]["status"] == "INSUFFICIENT_SAMPLES"

    r_th = fit_uncertainty_risk_thresholds(cal_df, art, coverage=0.90)
    iv = apply_conformal_intervals(test_df.iloc[:2], art, coverage=0.90)
    risk = assess_forecast_uncertainty_risk(iv, art, thresholds=r_th)
    assert risk["uncertainty_risk_level"] in {"LOW", "MODERATE", "HIGH", "CRITICAL"}
    assert len(risk["explanations"]) >= 2
