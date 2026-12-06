"""Reusable weather feature engineering for electricity demand forecasting."""

from __future__ import annotations

import pandas as pd

CORE_WEATHER_COLS: tuple[str, ...] = (
    "temperature_2m",
    "relative_humidity_2m",
    "apparent_temperature",
    "dew_point_2m",
    "precipitation",
    "cloud_cover",
    "wind_speed_10m",
    "shortwave_radiation",
)


def build_weather_features(
    weather_df: pd.DataFrame,
    timestamp_column: str = "timestamp",
    prefix: str = "wx_",
) -> pd.DataFrame:
    """Compute causal weather features from an hourly weather DataFrame.

    All rolling and difference calculations are strictly backward-looking (<= timestamp).
    """
    if timestamp_column not in weather_df.columns:
        raise KeyError(f"Missing timestamp column: {timestamp_column}")

    w = weather_df.copy()
    w[timestamp_column] = pd.to_datetime(w[timestamp_column])
    w = w.sort_values(timestamp_column).reset_index(drop=True)

    out = pd.DataFrame(index=w.index)
    out[timestamp_column] = w[timestamp_column]

    for col in CORE_WEATHER_COLS:
        if col in w.columns:
            out[f"{prefix}{col}"] = pd.to_numeric(w[col], errors="coerce").astype("float64")

    if f"{prefix}temperature_2m" in out.columns:
        temp = out[f"{prefix}temperature_2m"]
        out[f"{prefix}temp_diff_1h"] = temp.diff(1)
        out[f"{prefix}temp_diff_3h"] = temp.diff(3)
        out[f"{prefix}temp_diff_6h"] = temp.diff(6)
        out[f"{prefix}temp_roll_mean_24h"] = temp.rolling(24, min_periods=1).mean()
        out[f"{prefix}temp_roll_min_24h"] = temp.rolling(24, min_periods=1).min()
        out[f"{prefix}temp_roll_max_24h"] = temp.rolling(24, min_periods=1).max()
        out[f"{prefix}temp_roll_range_24h"] = out[f"{prefix}temp_roll_max_24h"] - out[f"{prefix}temp_roll_min_24h"]

    if f"{prefix}relative_humidity_2m" in out.columns:
        out[f"{prefix}humidity_roll_mean_24h"] = (
            out[f"{prefix}relative_humidity_2m"].rolling(24, min_periods=1).mean()
        )

    if f"{prefix}precipitation" in out.columns:
        precip = out[f"{prefix}precipitation"]
        out[f"{prefix}is_rain"] = (precip > 0.0).astype("int8")
        out[f"{prefix}precip_roll_sum_24h"] = precip.rolling(24, min_periods=1).sum()

    if f"{prefix}shortwave_radiation" in out.columns:
        out[f"{prefix}solar_roll_mean_24h"] = (
            out[f"{prefix}shortwave_radiation"].rolling(24, min_periods=1).mean()
        )

    return out
