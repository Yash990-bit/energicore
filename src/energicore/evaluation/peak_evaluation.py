"""Peak-load event evaluation, timing error, and alert lead-time analysis for Phase 7."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from energicore.operations.alert_engine import AlertEngine
from energicore.operations.peak_load import (
    PeakRiskThresholds,
    classify_peak_risk,
    fit_peak_thresholds,
    predict_24h_peak,
)


def evaluate_peak_and_alerts(
    forecasts_df: pd.DataFrame,
    train_df: pd.DataFrame,
    history_df: pd.DataFrame | None = None,
    timestamp_col: str = "timestamp",
    target_col: str = "total_consumption",
    unit: str = "MW",
    cooldown_hours: int = 6,
) -> dict[str, Any]:
    """Evaluate 24h peak magnitude/timing accuracy, peak-event detection, and alert behavior."""
    thresholds: PeakRiskThresholds = fit_peak_thresholds(
        train_df,
        timestamp_column=timestamp_col,
        target_column=target_col,
    )

    full_hist = (history_df if history_df is not None else train_df)[[timestamp_col, target_col]].copy()
    full_hist[timestamp_col] = pd.to_datetime(full_hist[timestamp_col])
    full_hist = full_hist.sort_values(timestamp_col).reset_index(drop=True)

    work = forecasts_df.copy()
    work["forecast_origin"] = pd.to_datetime(work["forecast_origin"])
    work["target_timestamp"] = pd.to_datetime(work["target_timestamp"])

    engine = AlertEngine(cooldown_hours=cooldown_hours)
    peak_errors: list[float] = []
    peak_biases: list[float] = []
    timing_errors_h: list[float] = []
    lead_times_h: list[float] = []
    tp = fp = fn = tn = 0
    risk_counts: dict[str, int] = {"LOW": 0, "MODERATE": 0, "HIGH": 0, "CRITICAL": 0}

    has_intervals = {"lower_bound", "upper_bound"}.issubset(work.columns)
    peak_iv_covered = 0
    peak_iv_total = 0

    for origin, grp in work.groupby("forecast_origin", sort=True):
        grp = grp.sort_values("target_timestamp")
        if grp["actual_demand"].isna().any() or grp["predicted_demand"].isna().any():
            continue

        idx_pred = int(grp["predicted_demand"].to_numpy().argmax())
        idx_act = int(grp["actual_demand"].to_numpy().argmax())
        pred_peak = float(grp["predicted_demand"].iloc[idx_pred])
        act_peak = float(grp["actual_demand"].iloc[idx_act])
        pred_peak_ts = pd.Timestamp(grp["target_timestamp"].iloc[idx_pred])
        act_peak_ts = pd.Timestamp(grp["target_timestamp"].iloc[idx_act])

        peak_errors.append(abs(pred_peak - act_peak))
        peak_biases.append(pred_peak - act_peak)
        timing_errors_h.append(abs((pred_peak_ts - act_peak_ts).total_seconds()) / 3600.0)

        pred_risk = classify_peak_risk(pred_peak, thresholds)
        act_risk = classify_peak_risk(act_peak, thresholds)
        risk_counts[pred_risk] = risk_counts.get(pred_risk, 0) + 1

        pred_elevated = pred_risk in {"HIGH", "CRITICAL"}
        act_elevated = act_risk in {"HIGH", "CRITICAL"}
        if pred_elevated and act_elevated:
            tp += 1
            lead_times_h.append((act_peak_ts - origin).total_seconds() / 3600.0)
        elif pred_elevated and not act_elevated:
            fp += 1
        elif not pred_elevated and act_elevated:
            fn += 1
        else:
            tn += 1

        if has_intervals:
            lo = float(grp["lower_bound"].iloc[idx_act])
            hi = float(grp["upper_bound"].iloc[idx_act])
            peak_iv_total += 1
            if lo <= act_peak <= hi:
                peak_iv_covered += 1

        origin_hist = full_hist[full_hist[timestamp_col] <= origin].tail(168)
        if origin_hist.empty:
            origin_hist = train_df.tail(168)

        peak_pred = predict_24h_peak(
            forecast_df=grp,
            history_df=origin_hist,
            origin_timestamp=origin,
            thresholds=thresholds,
            timestamp_column=timestamp_col,
            target_column=target_col,
        )
        engine.ingest_peak_prediction(peak_pred)

    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision is not None and recall is not None and (precision + recall) > 0)
        else None
    )
    alert_summary = engine.metrics()

    return {
        "n_origins_evaluated": int(len(peak_errors)),
        "unit": unit,
        "thresholds_fitted_on_train": {
            "moderate_p75": round(thresholds.moderate, 4),
            "high_p90": round(thresholds.high, 4),
            "critical_p97": round(thresholds.critical, 4),
        },
        "peak_magnitude_mae": round(float(np.mean(peak_errors)), 4) if peak_errors else None,
        "peak_magnitude_bias": round(float(np.mean(peak_biases)), 4) if peak_biases else None,
        "peak_timing_mae_hours": round(float(np.mean(timing_errors_h)), 4) if timing_errors_h else None,
        "elevated_peak_event_counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "elevated_peak_precision": round(precision, 4) if precision is not None else None,
        "elevated_peak_recall": round(recall, 4) if recall is not None else None,
        "elevated_peak_f1": round(f1, 4) if f1 is not None else None,
        "mean_alert_lead_time_hours": round(float(np.mean(lead_times_h)), 4) if lead_times_h else None,
        "peak_interval_coverage": round(peak_iv_covered / peak_iv_total, 4) if peak_iv_total > 0 else None,
        "predicted_risk_distribution": risk_counts,
        "alert_lifecycle_summary": alert_summary,
    }
