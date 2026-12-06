"""Weather-aware evaluation: peak-demand metrics, weather-regime slicing, and paired comparison."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from energicore.evaluation.metrics import compute_all_metrics


def evaluate_peak_demand(
    forecasts_df: pd.DataFrame,
    peak_threshold_kwh: float,
    unit: str = "kWh",
) -> dict[str, Any]:
    """Evaluate forecast accuracy during peak-demand hours (actual >= peak_threshold_kwh) and daily maxima."""
    peak_df = forecasts_df[forecasts_df["actual_demand"] >= peak_threshold_kwh]
    peak_metrics = (
        compute_all_metrics(peak_df["actual_demand"], peak_df["predicted_demand"], unit=unit)
        if not peak_df.empty
        else {"n_samples": 0, "unit": unit, "mae": None, "rmse": None, "wape_pct": None, "bias": None}
    )

    # Daily maximum demand magnitude & timing error per forecast origin
    work = forecasts_df.copy()
    work["target_timestamp"] = pd.to_datetime(work["target_timestamp"])
    max_errors: list[float] = []
    timing_errors: list[float] = []
    for _, grp in work.groupby("forecast_origin"):
        idx_true = grp["actual_demand"].idxmax()
        idx_pred = grp["predicted_demand"].idxmax()
        max_errors.append(abs(float(grp.loc[idx_true, "actual_demand"]) - float(grp.loc[idx_pred, "predicted_demand"])))
        t_true = grp.loc[idx_true, "target_timestamp"]
        t_pred = grp.loc[idx_pred, "target_timestamp"]
        timing_errors.append(abs((t_true - t_pred).total_seconds()) / 3600.0)

    return {
        "peak_threshold_kwh": float(peak_threshold_kwh),
        "peak_hour_metrics": peak_metrics,
        "daily_max_mae": round(float(np.mean(max_errors)), 4) if max_errors else None,
        "peak_timing_mae_hours": round(float(np.mean(timing_errors)), 4) if timing_errors else None,
        "n_origins": len(max_errors),
    }


def evaluate_by_weather_regime(
    forecasts_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    cold_threshold_c: float = 10.0,
    hot_threshold_c: float = 25.0,
    unit: str = "kWh",
) -> pd.DataFrame:
    """Group forecast accuracy into Cold / Mild / Hot regimes based on target-hour temperature."""
    w = weather_df[["timestamp", "temperature_2m"]].copy()
    w["timestamp"] = pd.to_datetime(w["timestamp"])
    fc = forecasts_df.copy()
    fc["target_timestamp"] = pd.to_datetime(fc["target_timestamp"])

    merged = fc.merge(w, left_on="target_timestamp", right_on="timestamp", how="inner")
    temp = merged["temperature_2m"]
    merged["regime"] = np.where(
        temp < cold_threshold_c,
        "cold",
        np.where(temp > hot_threshold_c, "hot", "mild"),
    )

    rows = []
    for regime, grp in merged.groupby("regime"):
        m = compute_all_metrics(grp["actual_demand"], grp["predicted_demand"], unit=unit)
        rows.append({"regime": str(regime), **m})
    return pd.DataFrame(rows)


def compare_weather_vs_control(
    control_forecasts_df: pd.DataFrame,
    weather_forecasts_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute paired per-origin MAE differences between a weather-aware model and control."""
    key_cols = ["forecast_origin", "target_timestamp", "horizon"]
    merged = control_forecasts_df.merge(
        weather_forecasts_df,
        on=key_cols,
        suffixes=("_ctrl", "_wx"),
    )
    if merged.empty:
        raise ValueError("No overlapping (origin, target_timestamp, horizon) pairs to compare.")

    merged["abs_err_ctrl"] = (merged["actual_demand_ctrl"] - merged["predicted_demand_ctrl"]).abs()
    merged["abs_err_wx"] = (merged["actual_demand_wx"] - merged["predicted_demand_wx"]).abs()

    per_origin = merged.groupby("forecast_origin")[["abs_err_ctrl", "abs_err_wx"]].mean()
    per_origin["diff_ctrl_minus_wx"] = per_origin["abs_err_ctrl"] - per_origin["abs_err_wx"]

    ctrl_mae = float(merged["abs_err_ctrl"].mean())
    wx_mae = float(merged["abs_err_wx"].mean())
    return {
        "n_paired_samples": int(len(merged)),
        "n_paired_origins": int(len(per_origin)),
        "control_mae": round(ctrl_mae, 4),
        "weather_mae": round(wx_mae, 4),
        "mae_improvement": round(ctrl_mae - wx_mae, 4),
        "mae_improvement_pct": round((ctrl_mae - wx_mae) / max(ctrl_mae, 1e-9) * 100.0, 4),
        "origins_improved_pct": round(float((per_origin["diff_ctrl_minus_wx"] > 0).mean() * 100.0), 2),
    }
