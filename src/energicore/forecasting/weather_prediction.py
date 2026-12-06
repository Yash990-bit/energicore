"""Production-ready weather-aware 24h forecast inference with explicit demand-only fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from energicore.features.feature_pipeline import FeatureConfig
from energicore.forecasting.base import validate_forecast_df
from energicore.forecasting.prediction import generate_forecast
from energicore.forecasting.weather_lightgbm import WeatherAwareLightGBMForecaster
from energicore.utils.logging_config import get_logger
from energicore.weather.base import WeatherQuery
from energicore.weather.open_meteo_client import OpenMeteoClient
from energicore.weather.response_parser import parse_open_meteo_response
from energicore.weather.weather_pipeline import load_weather_config, location_from_config
from energicore.weather.weather_schema import WeatherDataProduct
from energicore.weather.weather_validation import validate_weather_df

logger = get_logger("forecasting.weather_prediction")


def generate_weather_aware_forecast(
    demand_history_df: pd.DataFrame,
    origin_timestamp: str | pd.Timestamp | None = None,
    horizon: int = 24,
    weather_df: pd.DataFrame | None = None,
    weather_model: WeatherAwareLightGBMForecaster | None = None,
    weather_config_path: str | Path | None = None,
    models_dir: Path | None = None,
    feature_config: FeatureConfig | None = None,
    fallback_model_name: str = "lightgbm_direct",
    allow_fallback: bool = True,
    client: OpenMeteoClient | None = None,
    project_root: str | Path | None = None,
    timestamp_column: str = "timestamp",
    target_column: str = "total_consumption",
    target_unit: str = "kWh",
) -> pd.DataFrame:
    """Generate a 24h forecast using weather-aware LightGBM, falling back to Phase 2 if unavailable."""
    ts_col = pd.to_datetime(demand_history_df[timestamp_column])
    origin_ts = (
        pd.Timestamp(origin_timestamp)
        if origin_timestamp is not None
        else pd.Timestamp(ts_col.max())
    )

    fallback_reason: str | None = None
    w_meta: dict[str, Any] = {
        "weather_provider": None,
        "weather_model": None,
        "weather_retrieval_timestamp": None,
        "weather_forecast_initialization_timestamp": pd.NaT,
        "weather_feature_availability": "unavailable",
    }

    try:
        # 1. Load weather model if not provided
        if weather_model is None:
            if models_dir is None or not (models_dir / "weather_lightgbm").exists():
                raise FileNotFoundError("Weather-aware LightGBM artifact not found.")
            weather_model = WeatherAwareLightGBMForecaster.load(
                models_dir / "weather_lightgbm", feature_config=feature_config
            )

        # 2. Retrieve live weather if weather_df not supplied
        if weather_df is None:
            w_cfg = load_weather_config(config_path=weather_config_path, project_root=project_root)
            loc = location_from_config(w_cfg)  # raises ValueError if coordinates are null
            if client is None:
                req = w_cfg["request"]
                client = OpenMeteoClient(
                    timeout_seconds=int(req["timeout_seconds"]),
                    max_retries=int(req["max_retries"]),
                    backoff_seconds=float(req["backoff_seconds"]),
                )
            query = WeatherQuery(
                product=WeatherDataProduct.LIVE_FORECAST,
                location=loc,
                variables=tuple(w_cfg["variables"]),
                forecast_days=max(2, (horizon // 24) + 2),
            )
            fetch_res = client.fetch_live_forecast(query)
            weather_df = parse_open_meteo_response(fetch_res)

        # 3. Validate weather data
        val_rep = validate_weather_df(weather_df)
        if val_rep.overall_status.value == "FAIL":
            raise ValueError(f"Weather validation failed: {val_rep.status_counts}")

        fc = weather_model.predict_horizon(
            demand_history_df=demand_history_df,
            weather_context_df=weather_df,
            origin_timestamp=origin_ts,
            horizon=horizon,
            timestamp_column=timestamp_column,
            target_column=target_column,
        )
        validate_forecast_df(fc, expected_horizon=horizon)

        w_row = weather_df.iloc[0]
        fc["weather_provider"] = str(w_row.get("provider", "open_meteo"))
        fc["weather_model"] = str(w_row.get("weather_model", "best_match"))
        fc["weather_retrieval_timestamp"] = str(w_row.get("retrieval_timestamp", ""))
        fc["weather_forecast_initialization_timestamp"] = w_row.get(
            "forecast_initialization_timestamp", pd.NaT
        )
        fc["weather_feature_availability"] = "complete"
        fc["fallback_used"] = False
        fc["fallback_reason"] = ""
        return fc

    except Exception as exc:
        fallback_reason = str(exc)
        if not allow_fallback:
            raise
        logger.warning(
            "Weather-aware inference unavailable (%s). Falling back to demand-only model '%s'.",
            fallback_reason,
            fallback_model_name,
        )

    # Demand-only fallback (explicitly labeled, never presented as weather-aware)
    fb = generate_forecast(
        history_df=demand_history_df,
        origin_timestamp=origin_ts,
        horizon=horizon,
        model_name=fallback_model_name,
        models_dir=models_dir,
        feature_config=feature_config,
        timestamp_column=timestamp_column,
        target_column=target_column,
        target_unit=target_unit,
    )
    fb["experiment_type"] = "demand_only_fallback"
    fb["weather_provider"] = w_meta["weather_provider"]
    fb["weather_model"] = w_meta["weather_model"]
    fb["weather_retrieval_timestamp"] = w_meta["weather_retrieval_timestamp"]
    fb["weather_forecast_initialization_timestamp"] = w_meta["weather_forecast_initialization_timestamp"]
    fb["weather_feature_availability"] = "unavailable"
    fb["fallback_used"] = True
    fb["fallback_reason"] = fallback_reason or "unknown"
    return fb
