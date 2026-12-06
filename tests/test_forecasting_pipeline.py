"""End-to-end Phase 2 forecasting pipeline integration test on synthetic data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from energicore.forecasting.forecasting_pipeline import run_forecasting_pipeline


def test_end_to_end_forecasting_pipeline_synthetic(tmp_path: Path) -> None:
    proc_dir = tmp_path / "data" / "processed"
    cfg_dir = tmp_path / "configs"
    proc_dir.mkdir(parents=True)
    cfg_dir.mkdir(parents=True)

    # 600 hours (~25 days) synthetic hourly demand
    n = 600
    ts = pd.date_range("2014-01-01 00:00:00", periods=n, freq="1h")
    rng = np.random.default_rng(7)
    y = 500.0 + 100.0 * np.sin(2 * np.pi * np.arange(n) / 24.0) + rng.normal(0, 5.0, size=n)
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "total_consumption": y,
            "active_consumer_count": 10,
            "complete_consumer_count": 10,
            "outlier_consumer_count": 0,
        }
    )
    df.to_parquet(proc_dir / "hourly_aggregate_total.parquet", index=False)

    splits = {
        "train": {"start": ts[0].isoformat(), "end": ts[419].isoformat(), "unique_timestamps": 420},
        "validation": {"start": ts[420].isoformat(), "end": ts[509].isoformat(), "unique_timestamps": 90},
        "test": {"start": ts[510].isoformat(), "end": ts[599].isoformat(), "unique_timestamps": 90},
        "consumer_count": 10,
        "temporal_leakage_verified": True,
    }
    (proc_dir / "split_metadata.json").write_text(json.dumps(splits), encoding="utf-8")

    cfg = {
        "data": {
            "target_path": "data/processed/hourly_aggregate_total.parquet",
            "split_metadata_path": "data/processed/split_metadata.json",
            "timestamp_column": "timestamp",
            "target_column": "total_consumption",
            "target_unit": "kWh",
            "frequency": "1h",
        },
        "forecasting": {"horizon": 6, "backtest_stride_hours": 24, "min_history_hours": 168},
        "features": {
            "lags": [1, 24, 168],
            "rolling_windows": [6, 24],
            "rolling_stats": ["mean"],
            "calendar": {"include_cyclical": True, "include_annual_cyclical": False},
        },
        "models": {
            "random_seed": 42,
            "moving_average_windows": [6, 24],
            "lightgbm": {
                "n_estimators": 20,
                "learning_rate": 0.1,
                "num_leaves": 15,
                "early_stopping_rounds": 10,
                "n_jobs": 1,
            },
            "timesfm": {"enabled": False, "repo_id": "google/timesfm-2.5-200m-pytorch", "context_length": 64},
        },
        "paths": {
            "models_dir": "models/trained",
            "metadata_dir": "models/metadata",
            "predictions_dir": "data/predictions",
            "reports_dir": "reports/forecasting",
            "comparison_dir": "reports/model_comparison",
            "figures_dir": "reports/figures",
        },
        "logging": {"level": "INFO"},
    }
    (cfg_dir / "forecasting_config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    out = run_forecasting_pipeline(models_selector="all", project_root=tmp_path)
    assert out["selected_model"]
    assert (tmp_path / "models/metadata/model_registry.json").exists()
    assert (tmp_path / "models/trained/lightgbm/lightgbm_models.joblib").exists()
    assert (tmp_path / "data/predictions/validation_forecasts.parquet").exists()
    assert (tmp_path / "data/predictions/test_forecasts.parquet").exists()
    assert (tmp_path / "reports/model_comparison/model_comparison.csv").exists()
    assert (tmp_path / "reports/forecasting/feature_summary.json").exists()
