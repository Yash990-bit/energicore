"""End-to-end synthetic tests for WeatherAwareLightGBMForecaster, evaluation, and fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energicore.evaluation.weather_evaluation import (
    compare_weather_vs_control,
    evaluate_by_weather_regime,
    evaluate_peak_demand,
)
from energicore.features.feature_pipeline import FeatureConfig
from energicore.forecasting.weather_lightgbm import WeatherAwareLightGBMForecaster
from energicore.forecasting.weather_prediction import generate_weather_aware_forecast


def _synthetic_demand_and_weather(n_hours: int = 360) -> tuple[pd.DataFrame, pd.DataFrame]:
    ts = pd.date_range("2014-06-01 00:00:00", periods=n_hours, freq="1h")
    rng = np.random.default_rng(99)
    temp = 20.0 + 8.0 * np.sin(2 * np.pi * np.arange(n_hours) / 24.0) + rng.normal(0, 0.5, size=n_hours)
    demand = 1000.0 + 25.0 * np.maximum(temp - 22.0, 0.0) + 100.0 * np.sin(2 * np.pi * np.arange(n_hours) / 24.0)

    demand_df = pd.DataFrame({"timestamp": ts, "total_consumption": demand})
    weather_df = pd.DataFrame(
        {
            "timestamp": ts,
            "original_timestamp": ts,
            "timezone": "UTC",
            "utc_offset_seconds": 0,
            "location_id": "synthetic_loc",
            "temperature_2m": temp,
            "relative_humidity_2m": 60.0,
            "apparent_temperature": temp + 1.0,
            "dew_point_2m": temp - 5.0,
            "precipitation": 0.0,
            "rain": 0.0,
            "cloud_cover": 20.0,
            "wind_speed_10m": 4.0,
            "wind_direction_10m": 180.0,
            "wind_gusts_10m": 7.0,
            "shortwave_radiation": 250.0,
            "direct_radiation": 150.0,
            "diffuse_radiation": 100.0,
            "provider": "synthetic",
            "weather_model": "synthetic",
            "data_product_type": "historical_reanalysis",
            "retrieval_timestamp": "2014-06-20T00:00:00",
            "forecast_initialization_timestamp": pd.NaT,
            "forecast_lead_hours": np.nan,
        }
    )
    return demand_df, weather_df


def test_weather_lightgbm_end_to_end_and_operational_guard(tmp_path: Path) -> None:
    demand_df, weather_df = _synthetic_demand_and_weather(360)
    feat_cfg = FeatureConfig(lags=(1, 24), rolling_windows=(6, 24), rolling_stats=("mean",))

    model = WeatherAwareLightGBMForecaster(
        experiment_type="oracle",
        horizon=4,
        feature_config=feat_cfg,
        lgb_params={"n_estimators": 20, "learning_rate": 0.1, "num_leaves": 15, "n_jobs": 1},
        early_stopping_rounds=10,
    )
    tr_end = demand_df["timestamp"].iloc[279]
    va_start = demand_df["timestamp"].iloc[280]
    va_end = demand_df["timestamp"].iloc[329]

    model.fit(demand_df, weather_df, train_end=tr_end, val_start=va_start, val_end=va_end)
    saved = model.save(tmp_path / "weather_lgb")
    loaded = WeatherAwareLightGBMForecaster.load(saved, feature_config=feat_cfg)

    origin = pd.Timestamp(demand_df["timestamp"].iloc[335])
    fc = generate_weather_aware_forecast(
        demand_history_df=demand_df[demand_df["timestamp"] <= origin],
        origin_timestamp=origin,
        horizon=4,
        weather_df=weather_df,
        weather_model=loaded,
    )
    assert len(fc) == 4
    assert bool(fc["fallback_used"].iloc[0]) is False
    assert fc["weather_feature_availability"].iloc[0] == "complete"

    # Attach actuals and test peak, regime, and paired comparison
    actual_map = demand_df.set_index("timestamp")["total_consumption"]
    fc["actual_demand"] = [float(actual_map.loc[t]) for t in fc["target_timestamp"]]
    peak_res = evaluate_peak_demand(fc, peak_threshold_kwh=1050.0)
    assert peak_res["n_origins"] == 1
    regime_df = evaluate_by_weather_regime(fc, weather_df)
    assert not regime_df.empty
    cmp = compare_weather_vs_control(fc, fc)
    assert cmp["mae_improvement"] == pytest.approx(0.0)

    # Operational model must reject historical_reanalysis
    op_model = WeatherAwareLightGBMForecaster(
        experiment_type="forecast_vintage",
        horizon=4,
        feature_config=feat_cfg,
        lgb_params={"n_estimators": 10, "n_jobs": 1},
    )
    op_model.models = loaded.models
    op_model.feature_names = loaded.feature_names
    with pytest.raises(ValueError, match="Leakage guard"):
        op_model.predict_horizon(demand_df[demand_df["timestamp"] <= origin], weather_df, origin, horizon=4)


def test_weather_inference_falls_back_to_demand_only() -> None:
    demand_df, _ = _synthetic_demand_and_weather(100)
    origin = pd.Timestamp(demand_df["timestamp"].iloc[-1])
    fc = generate_weather_aware_forecast(
        demand_history_df=demand_df,
        origin_timestamp=origin,
        horizon=24,
        fallback_model_name="naive",
        allow_fallback=True,
    )
    assert len(fc) == 24
    assert bool(fc["fallback_used"].iloc[0]) is True
    assert fc["experiment_type"].iloc[0] == "demand_only_fallback"
    assert fc["weather_feature_availability"].iloc[0] == "unavailable"
