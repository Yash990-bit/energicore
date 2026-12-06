"""Peak-load prediction, training-derived risk classification, and evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PeakRiskThresholds:
    """Configurable peak-risk thresholds (kWh) fitted strictly on training data."""

    moderate: float
    high: float
    critical: float
    fitted_on: str = "train"

    def validate(self) -> None:
        if not (0.0 <= self.moderate <= self.high <= self.critical):
            raise ValueError(
                f"Thresholds must satisfy 0 <= moderate <= high <= critical, got {self}."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_peak_thresholds(
    train_df: pd.DataFrame,
    timestamp_column: str = "timestamp",
    target_column: str = "total_consumption",
    moderate_q: float = 0.75,
    high_q: float = 0.90,
    critical_q: float = 0.97,
) -> PeakRiskThresholds:
    """Fit peak-risk thresholds from daily 24h maximum demand in the training split only."""
    work = train_df[[timestamp_column, target_column]].copy()
    work[timestamp_column] = pd.to_datetime(work[timestamp_column])
    daily_max = work.set_index(timestamp_column)[target_column].resample("1D").max().dropna()
    if daily_max.empty:
        raise ValueError("Cannot fit peak thresholds on empty training series.")

    thresholds = PeakRiskThresholds(
        moderate=round(float(daily_max.quantile(moderate_q)), 4),
        high=round(float(daily_max.quantile(high_q)), 4),
        critical=round(float(daily_max.quantile(critical_q)), 4),
        fitted_on=f"train_daily_max_q({moderate_q},{high_q},{critical_q})",
    )
    thresholds.validate()
    return thresholds


def classify_peak_risk(peak_value: float, thresholds: PeakRiskThresholds) -> str:
    """Classify a predicted peak demand value into LOW / MODERATE / HIGH / CRITICAL."""
    thresholds.validate()
    if peak_value >= thresholds.critical:
        return "CRITICAL"
    if peak_value >= thresholds.high:
        return "HIGH"
    if peak_value >= thresholds.moderate:
        return "MODERATE"
    return "LOW"


def predict_24h_peak(
    forecast_df: pd.DataFrame,
    history_df: pd.DataFrame,
    origin_timestamp: pd.Timestamp,
    thresholds: PeakRiskThresholds,
    recent_window_hours: int = 168,
    timestamp_column: str = "timestamp",
    target_column: str = "total_consumption",
) -> dict[str, Any]:
    """Compute next-24h peak-load intelligence from a 24h forecast and causal history."""
    if forecast_df.empty:
        raise ValueError("Cannot compute peak prediction from empty forecast_df.")

    origin_ts = pd.Timestamp(origin_timestamp)
    idx_max = forecast_df["predicted_demand"].idxmax()
    peak_row = forecast_df.loc[idx_max]
    pred_peak = float(peak_row["predicted_demand"])
    pred_ts = pd.Timestamp(peak_row["target_timestamp"])
    pred_h = int(peak_row["horizon"])

    hist = history_df[pd.to_datetime(history_df[timestamp_column]) <= origin_ts].sort_values(
        timestamp_column
    )
    if hist.empty:
        raise ValueError(f"No historical demand <= {origin_ts} for baseline peak.")

    recent_slice = hist.iloc[-recent_window_hours:]
    recent_baseline_peak = float(recent_slice[target_column].max())
    peak_dev = pred_peak - recent_baseline_peak
    peak_dev_pct = (peak_dev / recent_baseline_peak * 100.0) if recent_baseline_peak > 0 else 0.0

    return {
        "forecast_origin": origin_ts.isoformat(),
        "predicted_peak_value": round(pred_peak, 4),
        "predicted_peak_timestamp": pred_ts.isoformat(),
        "predicted_peak_horizon": pred_h,
        "recent_baseline_peak": round(recent_baseline_peak, 4),
        "peak_deviation": round(peak_dev, 4),
        "peak_deviation_percentage": round(peak_dev_pct, 4),
        "peak_risk_level": classify_peak_risk(pred_peak, thresholds),
        "target_unit": str(peak_row.get("target_unit", "kWh")),
        "model_name": str(peak_row.get("model_name", "unknown")),
    }


def evaluate_peak_predictions(
    forecasts_df: pd.DataFrame,
    history_df: pd.DataFrame,
    high_threshold_kwh: float,
    recent_window_hours: int = 24,
    timestamp_column: str = "timestamp",
    target_column: str = "total_consumption",
) -> dict[str, Any]:
    """Evaluate forecast-based peak prediction vs a causal trailing-window peak baseline."""
    hist_sorted = history_df[[timestamp_column, target_column]].copy()
    hist_sorted[timestamp_column] = pd.to_datetime(hist_sorted[timestamp_column])
    hist_sorted = hist_sorted.sort_values(timestamp_column).set_index(timestamp_column)

    work = forecasts_df.copy()
    work["target_timestamp"] = pd.to_datetime(work["target_timestamp"])
    work["forecast_origin"] = pd.to_datetime(work["forecast_origin"])

    pred_peaks: list[float] = []
    true_peaks: list[float] = []
    base_peaks: list[float] = []
    ts_errors: list[float] = []

    for origin, grp in work.groupby("forecast_origin"):
        idx_p = grp["predicted_demand"].idxmax()
        idx_t = grp["actual_demand"].idxmax()
        pred_peaks.append(float(grp.loc[idx_p, "predicted_demand"]))
        true_peaks.append(float(grp.loc[idx_t, "actual_demand"]))

        t_p = grp.loc[idx_p, "target_timestamp"]
        t_t = grp.loc[idx_t, "target_timestamp"]
        ts_errors.append(abs((t_p - t_t).total_seconds()) / 3600.0)

        hist_slice = hist_sorted.loc[:origin].iloc[-recent_window_hours:]
        base_peaks.append(float(hist_slice[target_column].max()))

    p_arr = np.asarray(pred_peaks, dtype=np.float64)
    t_arr = np.asarray(true_peaks, dtype=np.float64)
    b_arr = np.asarray(base_peaks, dtype=np.float64)

    # High-peak binary classification metrics (ground truth = actual_peak >= high_threshold_kwh)
    y_true_bin = t_arr >= high_threshold_kwh
    y_pred_bin = p_arr >= high_threshold_kwh
    tp = int((y_true_bin & y_pred_bin).sum())
    fp = int((~y_true_bin & y_pred_bin).sum())
    fn = int((y_true_bin & ~y_pred_bin).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision is not None and recall is not None and (precision + recall) > 0)
        else None
    )

    return {
        "n_origins": len(p_arr),
        "high_threshold_kwh": float(high_threshold_kwh),
        "forecast_peak_mae": round(float(np.mean(np.abs(t_arr - p_arr))), 4),
        "forecast_peak_rmse": round(float(np.sqrt(np.mean((t_arr - p_arr) ** 2))), 4),
        "baseline_peak_mae": round(float(np.mean(np.abs(t_arr - b_arr))), 4),
        "baseline_peak_rmse": round(float(np.sqrt(np.mean((t_arr - b_arr) ** 2))), 4),
        "peak_timestamp_mae_hours": round(float(np.mean(ts_errors)), 4),
        "peak_underestimation_rate_pct": round(float((p_arr < t_arr).mean() * 100.0), 2),
        "high_peak_precision": round(precision, 4) if precision is not None else None,
        "high_peak_recall": round(recall, 4) if recall is not None else None,
        "high_peak_f1": round(f1, 4) if f1 is not None else None,
        "true_high_peaks": int(y_true_bin.sum()),
    }
