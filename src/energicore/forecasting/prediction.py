"""Reusable 24-hour forecast generation interface using persisted models."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from energicore.features.feature_pipeline import FeatureConfig
from energicore.forecasting.base import BaseForecaster, validate_forecast_df
from energicore.forecasting.lightgbm_model import DirectLightGBMForecaster
from energicore.forecasting.moving_average import MovingAverageForecaster
from energicore.forecasting.naive import NaiveForecaster
from energicore.forecasting.seasonal_naive import SeasonalNaiveForecaster


def load_forecaster(
    model_name: str = "lightgbm_direct",
    models_dir: Path | None = None,
    feature_config: FeatureConfig | None = None,
    target_unit: str = "kWh",
) -> BaseForecaster:
    """Load a trained ML forecaster from disk or instantiate a baseline forecaster."""
    if model_name == "lightgbm_direct":
        if models_dir is None:
            raise ValueError("models_dir is required to load lightgbm_direct.")
        return DirectLightGBMForecaster.load(models_dir / "lightgbm", feature_config=feature_config)
    if model_name == "naive":
        return NaiveForecaster(target_unit=target_unit)
    if model_name == "seasonal_naive_24h":
        return SeasonalNaiveForecaster(season_length=24, target_unit=target_unit)
    if model_name == "seasonal_naive_168h":
        return SeasonalNaiveForecaster(season_length=168, target_unit=target_unit)
    if model_name.startswith("moving_average_"):
        win = int(model_name.replace("moving_average_", "").replace("h", ""))
        return MovingAverageForecaster(window=win, target_unit=target_unit)
    raise ValueError(f"Unsupported model_name for prediction: {model_name}")


def generate_forecast(
    history_df: pd.DataFrame,
    origin_timestamp: str | pd.Timestamp | None = None,
    horizon: int = 24,
    model: BaseForecaster | None = None,
    model_name: str = "lightgbm_direct",
    models_dir: Path | None = None,
    feature_config: FeatureConfig | None = None,
    timestamp_column: str = "timestamp",
    target_column: str = "total_consumption",
    target_unit: str = "kWh",
) -> pd.DataFrame:
    """Generate and validate a structured multi-horizon forecast from historical context."""
    ts_col = pd.to_datetime(history_df[timestamp_column])
    origin_ts = (
        pd.Timestamp(origin_timestamp)
        if origin_timestamp is not None
        else pd.Timestamp(ts_col.max())
    )
    forecaster = model or load_forecaster(
        model_name=model_name,
        models_dir=models_dir,
        feature_config=feature_config,
        target_unit=target_unit,
    )
    fc_df = forecaster.predict_horizon(
        history_df=history_df,
        origin_timestamp=origin_ts,
        horizon=horizon,
        timestamp_column=timestamp_column,
        target_column=target_column,
    )
    validate_forecast_df(fc_df, expected_horizon=horizon)
    return fc_df
