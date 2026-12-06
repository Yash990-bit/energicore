"""Tests for DirectLightGBMForecaster training, persistence, and leakage safety."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from energicore.features.feature_pipeline import FeatureConfig
from energicore.forecasting.lightgbm_model import DirectLightGBMForecaster


def test_lightgbm_train_predict_save_load(tmp_path: Path) -> None:
    n = 360
    ts = pd.date_range("2014-01-01 00:00:00", periods=n, freq="1h")
    rng = np.random.default_rng(42)
    y = 200.0 + 50.0 * np.sin(2 * np.pi * np.arange(n) / 24.0) + rng.normal(0, 2.0, size=n)
    df = pd.DataFrame({"timestamp": ts, "total_consumption": y})

    train_df = df.iloc[:280].copy()
    val_df = df.iloc[280:320].copy()

    feat_cfg = FeatureConfig(lags=(1, 24), rolling_windows=(6, 24), rolling_stats=("mean",))
    model = DirectLightGBMForecaster(
        horizon=4,
        feature_config=feat_cfg,
        lgb_params={"n_estimators": 30, "learning_rate": 0.1, "num_leaves": 15, "n_jobs": 1},
        early_stopping_rounds=10,
        random_seed=42,
    )
    model.fit(train_df, val_df=val_df)
    assert len(model.models) == 4

    origin = pd.Timestamp(val_df["timestamp"].iloc[10])
    fc1 = model.predict_horizon(df[df["timestamp"] <= origin], origin, horizon=4)
    assert len(fc1) == 4
    assert np.all(np.isfinite(fc1["predicted_demand"]))

    saved_dir = model.save(tmp_path / "lgb")
    loaded = DirectLightGBMForecaster.load(saved_dir, feature_config=feat_cfg)
    fc2 = loaded.predict_horizon(df[df["timestamp"] <= origin], origin, horizon=4)
    pd.testing.assert_frame_equal(fc1, fc2)
