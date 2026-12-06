"""Energy-specific weather features: CDH, HDH, interactions, and training-fitted climatology."""

from __future__ import annotations

import numpy as np
import pandas as pd


def fit_temperature_climatology(
    train_weather_df: pd.DataFrame,
    timestamp_column: str = "timestamp",
    temp_column: str = "temperature_2m",
) -> pd.DataFrame:
    """Fit (month, hour) mean temperature climatology strictly on training data."""
    w = train_weather_df[[timestamp_column, temp_column]].copy()
    ts = pd.to_datetime(w[timestamp_column])
    w["_month"] = ts.dt.month
    w["_hour"] = ts.dt.hour
    clim = w.groupby(["_month", "_hour"], as_index=False)[temp_column].mean()
    return clim.rename(columns={temp_column: "climatology_temp_c"})


def build_energy_weather_features(
    weather_df: pd.DataFrame,
    cooling_base_c: float = 22.0,
    heating_base_c: float = 18.0,
    climatology_df: pd.DataFrame | None = None,
    timestamp_column: str = "timestamp",
    temp_column: str = "temperature_2m",
    apparent_column: str = "apparent_temperature",
    humidity_column: str = "relative_humidity_2m",
    prefix: str = "ewx_",
) -> pd.DataFrame:
    """Compute Cooling/Heating Degree Hours (CDH/HDH), cumulative sums, and interactions."""
    w = weather_df.copy()
    w[timestamp_column] = pd.to_datetime(w[timestamp_column])
    w = w.sort_values(timestamp_column).reset_index(drop=True)

    temp = pd.to_numeric(w[temp_column], errors="coerce").astype("float64")
    cdh = np.maximum(temp - float(cooling_base_c), 0.0)
    hdh = np.maximum(float(heating_base_c) - temp, 0.0)

    out = pd.DataFrame({timestamp_column: w[timestamp_column]})
    out[f"{prefix}cdh"] = cdh
    out[f"{prefix}hdh"] = hdh

    for win in (6, 12, 24):
        out[f"{prefix}cdh_sum_{win}h"] = out[f"{prefix}cdh"].rolling(win, min_periods=1).sum()
        out[f"{prefix}hdh_sum_{win}h"] = out[f"{prefix}hdh"].rolling(win, min_periods=1).sum()

    hour = w[timestamp_column].dt.hour.astype("float64")
    is_weekend = (w[timestamp_column].dt.dayofweek >= 5).astype("float64")

    out[f"{prefix}temp_x_hour"] = temp * hour
    out[f"{prefix}cdh_x_hour"] = out[f"{prefix}cdh"] * hour
    out[f"{prefix}hdh_x_hour"] = out[f"{prefix}hdh"] * hour
    out[f"{prefix}temp_x_weekend"] = temp * is_weekend

    if apparent_column in w.columns and humidity_column in w.columns:
        app = pd.to_numeric(w[apparent_column], errors="coerce").astype("float64")
        hum = pd.to_numeric(w[humidity_column], errors="coerce").astype("float64")
        out[f"{prefix}apparent_x_humidity"] = app * hum

    if climatology_df is not None:
        key_df = pd.DataFrame(
            {"_month": w[timestamp_column].dt.month, "_hour": w[timestamp_column].dt.hour}
        )
        merged = key_df.merge(climatology_df, on=["_month", "_hour"], how="left")
        out[f"{prefix}temp_climatology_anomaly"] = temp - merged["climatology_temp_c"].to_numpy()

    return out
