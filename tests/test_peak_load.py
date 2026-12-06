"""Tests for peak-load thresholds, 24h peak prediction, and peak evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energicore.operations.peak_load import (
    PeakRiskThresholds,
    classify_peak_risk,
    evaluate_peak_predictions,
    fit_peak_thresholds,
    predict_24h_peak,
)


def test_peak_thresholds_and_classification() -> None:
    ts = pd.date_range("2014-01-01 00:00:00", periods=240, freq="1h")
    df = pd.DataFrame({"timestamp": ts, "total_consumption": np.linspace(100.0, 500.0, 240)})
    th = fit_peak_thresholds(df, moderate_q=0.5, high_q=0.8, critical_q=0.95)
    th.validate()
    assert classify_peak_risk(th.critical + 1.0, th) == "CRITICAL"
    assert classify_peak_risk(th.high, th) == "HIGH"
    assert classify_peak_risk(th.moderate, th) == "MODERATE"
    assert classify_peak_risk(0.0, th) == "LOW"


def test_predict_24h_peak_and_evaluation() -> None:
    origin = pd.Timestamp("2014-01-10 23:00:00")
    hist_ts = pd.date_range("2014-01-01 00:00:00", periods=240, freq="1h")
    hist_df = pd.DataFrame({"timestamp": hist_ts, "total_consumption": [100.0] * 240})

    fc_ts = pd.date_range(origin + pd.Timedelta(hours=1), periods=24, freq="1h")
    preds = [100.0] * 24
    preds[14] = 250.0  # horizon 15 peak
    actuals = [100.0] * 24
    actuals[15] = 260.0  # actual horizon 16 peak

    fc_df = pd.DataFrame(
        {
            "forecast_origin": origin,
            "target_timestamp": fc_ts,
            "horizon": list(range(1, 25)),
            "predicted_demand": preds,
            "actual_demand": actuals,
            "model_name": "lightgbm_direct",
            "target_unit": "kWh",
        }
    )

    th = PeakRiskThresholds(moderate=150.0, high=200.0, critical=300.0)
    peak = predict_24h_peak(fc_df, hist_df, origin, th)
    assert peak["predicted_peak_value"] == pytest.approx(250.0)
    assert peak["predicted_peak_horizon"] == 15
    assert peak["peak_risk_level"] == "HIGH"
    assert peak["peak_deviation"] == pytest.approx(150.0)

    ev = evaluate_peak_predictions(fc_df, hist_df, high_threshold_kwh=200.0)
    assert ev["forecast_peak_mae"] == pytest.approx(10.0)
    assert ev["peak_timestamp_mae_hours"] == pytest.approx(1.0)
    assert ev["high_peak_f1"] == pytest.approx(1.0)
