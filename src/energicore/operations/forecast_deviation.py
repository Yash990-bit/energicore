"""Forecast deviation intelligence: error slicing, persistent bias, and severity tagging."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def analyze_forecast_deviations(
    forecasts_df: pd.DataFrame,
    warning_pct: float = 5.0,
    critical_pct: float = 10.0,
    systematic_window_origins: int = 7,
) -> dict[str, Any]:
    """Analyze forecast-vs-actual deviations without temporal leakage."""
    if forecasts_df.empty:
        raise ValueError("Cannot analyze deviations on empty forecasts_df.")

    df = forecasts_df.copy()
    df["target_timestamp"] = pd.to_datetime(df["target_timestamp"])
    df["forecast_origin"] = pd.to_datetime(df["forecast_origin"])

    actual = df["actual_demand"].to_numpy(dtype=np.float64)
    pred = df["predicted_demand"].to_numpy(dtype=np.float64)
    abs_err = np.abs(actual - pred)
    signed_bias = pred - actual
    rel_err_pct = np.where(np.abs(actual) > 1e-9, abs_err / np.abs(actual) * 100.0, np.nan)

    df["abs_error"] = abs_err
    df["signed_bias"] = signed_bias
    df["rel_error_pct"] = rel_err_pct
    df["deviation_severity"] = np.where(
        rel_err_pct >= critical_pct,
        "CRITICAL",
        np.where(rel_err_pct >= warning_pct, "WARNING", "NORMAL"),
    )
    df["hour_of_day"] = df["target_timestamp"].dt.hour
    df["day_of_week"] = df["target_timestamp"].dt.dayofweek

    by_hour = (
        df.groupby("hour_of_day")["abs_error"]
        .mean()
        .round(2)
        .to_dict()
    )
    by_dow = (
        df.groupby("day_of_week")["abs_error"]
        .mean()
        .round(2)
        .to_dict()
    )

    origin_bias = (
        df.groupby("forecast_origin")["signed_bias"]
        .mean()
        .sort_index()
    )
    rolling_bias = origin_bias.rolling(systematic_window_origins, min_periods=systematic_window_origins).mean()
    # Flag systematic bias if rolling mean signed bias exceeds warning_pct of mean actual
    mean_actual = float(np.mean(np.abs(actual)))
    bias_thresh = (warning_pct / 100.0) * mean_actual
    systematic_origins = int((rolling_bias.abs() >= bias_thresh).sum())

    sev_counts = {str(k): int(v) for k, v in df["deviation_severity"].value_counts().items()}
    return {
        "n_samples": int(len(df)),
        "n_origins": int(df["forecast_origin"].nunique()),
        "mean_abs_error": round(float(np.mean(abs_err)), 4),
        "mean_rel_error_pct": round(float(np.nanmean(rel_err_pct)), 4),
        "mean_signed_bias": round(float(np.mean(signed_bias)), 4),
        "severity_counts": sev_counts,
        "systematic_bias_origins": systematic_origins,
        "mae_by_hour_of_day": {int(k): float(v) for k, v in by_hour.items()},
        "mae_by_day_of_week": {int(k): float(v) for k, v in by_dow.items()},
    }
