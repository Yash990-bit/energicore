"""Tests for data-center telemetry schema validation and FastAPI endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from energicore.api.app import create_app
from energicore.features.feature_pipeline import FeatureConfig
from energicore.forecasting.lightgbm_model import DirectLightGBMForecaster
from energicore.operations.telemetry_schema import (
    FacilityTelemetryRecord,
    validate_telemetry_dataframe,
)


def test_facility_telemetry_schema_validation() -> None:
    rec = FacilityTelemetryRecord(
        facility_id="dc-sim-01",
        timestamp=pd.Timestamp("2025-01-01T00:00:00"),
        total_power_kw=1200.0,
        it_load_kw=900.0,
        cooling_power_kw=300.0,
        pue=1.33,
        utilization_percentage=75.0,
    )
    rec.validate()

    bad = FacilityTelemetryRecord(
        facility_id="dc-sim-01",
        timestamp=pd.Timestamp("2025-01-01T00:00:00"),
        total_power_kw=100.0,
        pue=0.9,  # invalid PUE < 1.0
    )
    with pytest.raises(ValueError, match="PUE must be >= 1.0"):
        bad.validate()

    df = pd.DataFrame(
        {
            "facility_id": ["dc-sim-01"],
            "timestamp": ["2025-01-01T00:00:00"],
            "total_power_kw": [1200.0],
            "pue": [1.33],
        }
    )
    assert validate_telemetry_dataframe(df)["valid"] is True


def test_fastapi_endpoints_on_synthetic_project(tmp_path: Path) -> None:
    proc_dir = tmp_path / "data" / "processed"
    cfg_dir = tmp_path / "configs"
    models_dir = tmp_path / "models" / "trained"
    proc_dir.mkdir(parents=True)
    cfg_dir.mkdir(parents=True)

    n = 260
    ts = pd.date_range("2014-01-01 00:00:00", periods=n, freq="1h")
    y = 500.0 + 100.0 * np.sin(2 * np.pi * np.arange(n) / 24.0)
    df = pd.DataFrame({"timestamp": ts, "total_consumption": y})
    df.to_parquet(proc_dir / "hourly_aggregate_total.parquet", index=False)

    splits = {
        "train": {"start": ts[0].isoformat(), "end": ts[199].isoformat(), "unique_timestamps": 200},
        "validation": {"start": ts[200].isoformat(), "end": ts[229].isoformat(), "unique_timestamps": 30},
        "test": {"start": ts[230].isoformat(), "end": ts[259].isoformat(), "unique_timestamps": 30},
    }
    (proc_dir / "split_metadata.json").write_text(json.dumps(splits), encoding="utf-8")

    f_cfg = {
        "data": {
            "target_path": "data/processed/hourly_aggregate_total.parquet",
            "split_metadata_path": "data/processed/split_metadata.json",
            "timestamp_column": "timestamp",
            "target_column": "total_consumption",
            "target_unit": "kWh",
            "frequency": "1h",
        },
        "forecasting": {"horizon": 24, "backtest_stride_hours": 24, "min_history_hours": 168},
        "features": {
            "lags": [1, 24, 168],
            "rolling_windows": [6, 24],
            "rolling_stats": ["mean"],
            "calendar": {"include_cyclical": True, "include_annual_cyclical": False},
        },
        "paths": {"models_dir": "models/trained"},
    }
    (cfg_dir / "forecasting_config.yaml").write_text(yaml.safe_dump(f_cfg), encoding="utf-8")

    feat_cfg = FeatureConfig(lags=(1, 24, 168), rolling_windows=(6, 24), rolling_stats=("mean",), include_annual_cyclical=False)
    lgb = DirectLightGBMForecaster(
        horizon=4,
        feature_config=feat_cfg,
        lgb_params={"n_estimators": 10, "n_jobs": 1},
    )
    lgb.fit(df.iloc[:200], train_end=ts[199])
    lgb.save(models_dir / "lightgbm")

    app = create_app(project_root=tmp_path)
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    fc_resp = client.get("/energy/forecast?horizon=4")
    assert fc_resp.status_code == 200
    assert len(fc_resp.json()["forecasts"]) == 4
    assert fc_resp.json()["weather_and_fallback"]["fallback_used"] is True

    peak_resp = client.get("/energy/peak?horizon=4")
    assert peak_resp.status_code == 200
    assert "peak_risk_level" in peak_resp.json()["peak_load"]

    assert client.get("/energy/anomalies?horizon=4").status_code == 200
    assert client.get("/energy/alerts?horizon=4").status_code == 200
    assert client.get("/energy/forecast?horizon=99").status_code == 422
