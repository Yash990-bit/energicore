"""Tests for statistical MAD, residual MAD, and IsolationForest anomaly detection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energicore.operations.anomaly_detection import (
    IsolationForestAnomalyDetector,
    detect_residual_anomalies,
    detect_statistical_anomalies,
    summarize_anomalies,
)


def test_statistical_mad_detects_spike_and_drop() -> None:
    n = 240
    ts = pd.date_range("2014-01-01 00:00:00", periods=n, freq="1h")
    rng = np.random.default_rng(11)
    y = 500.0 + rng.normal(0, 5.0, size=n)
    y[200] = 900.0  # clear spike
    y[220] = 100.0  # clear drop
    df = pd.DataFrame({"timestamp": ts, "total_consumption": y})

    recs = detect_statistical_anomalies(df, window_hours=72, z_threshold=3.5)
    types = {r.anomaly_type for r in recs}
    assert "SPIKE" in types
    assert "DROP" in types
    summary = summarize_anomalies(recs)
    assert summary["total_anomalies"] >= 2


def test_residual_and_isolation_forest_detectors() -> None:
    n = 200
    ts = pd.date_range("2014-01-01 00:00:00", periods=n, freq="1h")
    rng = np.random.default_rng(22)
    y = 200.0 + rng.normal(0, 2.0, size=n)
    y[180] = 600.0
    df = pd.DataFrame({"timestamp": ts, "total_consumption": y})

    iso = IsolationForestAnomalyDetector(contamination=0.02, random_seed=42).fit(df.iloc[:150])
    iso_recs = iso.detect(df.iloc[150:])
    assert any(pd.Timestamp(r.timestamp) == ts[180] for r in iso_recs)

    fc_df = pd.DataFrame(
        {
            "target_timestamp": ts[175:185],
            "actual_demand": y[175:185],
            "predicted_demand": np.full(10, 200.0),
        }
    )
    res_recs = detect_residual_anomalies(fc_df, reference_residuals=rng.normal(0, 2.0, size=100), z_threshold=3.0)
    assert len(res_recs) >= 1
    assert res_recs[0].anomaly_type == "RESIDUAL_SPIKE"
