"""Tests for forecast deviation intelligence and deduplicated alert engine."""

from __future__ import annotations

import pandas as pd
import pytest

from energicore.operations.alert_engine import AlertEngine, AlertStatus
from energicore.operations.anomaly_detection import AnomalyRecord
from energicore.operations.forecast_deviation import analyze_forecast_deviations


def test_forecast_deviation_analysis() -> None:
    ts = pd.date_range("2014-01-01 00:00:00", periods=48, freq="1h")
    df = pd.DataFrame(
        {
            "forecast_origin": [ts[0]] * 24 + [ts[24]] * 24,
            "target_timestamp": ts,
            "actual_demand": [100.0] * 48,
            "predicted_demand": [100.0] * 40 + [120.0] * 8,  # 20% error on last 8
        }
    )
    rep = analyze_forecast_deviations(df, warning_pct=5.0, critical_pct=10.0)
    assert rep["n_samples"] == 48
    assert rep["severity_counts"]["CRITICAL"] == 8
    assert rep["severity_counts"]["NORMAL"] == 40


def test_alert_engine_deduplication_and_lifecycle() -> None:
    engine = AlertEngine(cooldown_hours=6)
    r1 = AnomalyRecord(
        anomaly_id="a1",
        timestamp="2014-01-01T01:00:00",
        observed_value=500.0,
        expected_value=200.0,
        residual=300.0,
        anomaly_score=5.0,
        anomaly_type="SPIKE",
        severity="HIGH",
        detection_method="rolling_median_mad",
        explanation="Spike 1",
        detection_timestamp="2014-01-01T01:00:00",
        source_data_reference="test",
    )
    r2 = AnomalyRecord(
        anomaly_id="a2",
        timestamp="2014-01-01T03:00:00",  # within 6h cooldown
        observed_value=510.0,
        expected_value=200.0,
        residual=310.0,
        anomaly_score=5.1,
        anomaly_type="SPIKE",
        severity="HIGH",
        detection_method="rolling_median_mad",
        explanation="Spike 2",
        detection_timestamp="2014-01-01T03:00:00",
        source_data_reference="test",
    )
    emitted = engine.ingest_anomalies([r1, r2])
    assert len(emitted) == 1
    assert engine.suppressed_duplicates == 1
    assert engine.metrics()["duplicate_suppression_rate_pct"] == pytest.approx(50.0)

    aid = emitted[0].alert_id
    engine.transition_status(aid, AlertStatus.ACKNOWLEDGED)
    assert engine.get_alerts(status="ACKNOWLEDGED")[0]["alert_id"] == aid
