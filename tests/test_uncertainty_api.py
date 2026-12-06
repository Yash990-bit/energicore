"""Tests for FastAPI uncertainty endpoints and validation/error handling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from fastapi.testclient import TestClient

from energicore.api.app import create_app
from energicore.features.feature_pipeline import FeatureConfig
from energicore.forecasting.lightgbm_model import DirectLightGBMForecaster
from energicore.uncertainty.calibration import save_calibration_artifact
from energicore.uncertainty.schemas import CalibrationArtifact


def test_uncertainty_api_endpoints(tmp_path: Path) -> None:
    proc_dir = tmp_path / "data" / "processed"
    cfg_dir = tmp_path / "configs"
    models_dir = tmp_path / "models" / "trained"
    cal_dir = tmp_path / "models" / "metadata" / "uncertainty"
    rep_dir = tmp_path / "reports" / "uncertainty"
    for d in [proc_dir, cfg_dir, cal_dir, rep_dir]:
        d.mkdir(parents=True, exist_ok=True)

    n = 240
    ts = pd.date_range("2014-01-01 00:00:00", periods=n, freq="1h")
    df = pd.DataFrame({"timestamp": ts, "total_consumption": 500.0 + 50.0 * np.sin(np.arange(n) / 4.0)})
    df.to_parquet(proc_dir / "hourly_aggregate_total.parquet", index=False)

    splits = {
        "train": {"start": ts[0].isoformat(), "end": ts[199].isoformat(), "unique_timestamps": 200},
        "validation": {"start": ts[200].isoformat(), "end": ts[219].isoformat(), "unique_timestamps": 20},
        "test": {"start": ts[220].isoformat(), "end": ts[239].isoformat(), "unique_timestamps": 20},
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
        "forecasting": {"horizon": 4, "backtest_stride_hours": 24, "min_history_hours": 168},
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
    lgb = DirectLightGBMForecaster(horizon=4, feature_config=feat_cfg, lgb_params={"n_estimators": 10, "n_jobs": 1})
    lgb.fit(df.iloc[:200], train_end=ts[199])
    lgb.save(models_dir / "lightgbm")

    art = CalibrationArtifact(
        model_name="lightgbm_direct",
        model_version="lgb-4.7.0",
        target_unit="kWh",
        calibration_method="split_conformal_absolute_residual",
        quantile_method="finite_sample_conformal",
        calibration_split="validation",
        calibration_start=ts[200].isoformat(),
        calibration_end=ts[219].isoformat(),
        calibration_origins=10,
        horizon=4,
        min_samples_per_horizon=5,
        coverage_levels=[0.90],
        quantiles_by_coverage={"0.90": {"1": 10.0, "2": 12.0, "3": 14.0, "4": 16.0}},
        sample_counts_by_horizon={"1": 10, "2": 10, "3": 10, "4": 10},
        created_at="2026-01-01T00:00:00Z",
    )
    save_calibration_artifact(art, cal_dir)
    (rep_dir / "uncertainty_evaluation.json").write_text(json.dumps({"status": "ok"}), encoding="utf-8")

    client = TestClient(create_app(project_root=tmp_path))

    r_ok = client.get("/energy/forecast/uncertainty?horizon=4&coverage=0.90&model=lightgbm_direct")
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert len(body["forecasts"]) == 4
    assert body["forecasts"][0]["lower_bound"] <= body["forecasts"][0]["upper_bound"]

    assert client.get("/energy/uncertainty/metrics").status_code == 200
    assert client.get("/energy/forecast/uncertainty?model=unknown_model").status_code == 404
    assert client.get("/energy/forecast/uncertainty?horizon=4&coverage=0.50").status_code == 400
    assert client.get("/energy/forecast/uncertainty?horizon=99").status_code == 422
