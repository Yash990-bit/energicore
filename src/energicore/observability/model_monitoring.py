"""Model prediction distribution and delayed-actual performance degradation monitoring."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from energicore.evaluation.metrics import compute_all_metrics


def summarize_prediction_distribution(predictions: Any) -> dict[str, Any]:
    """Compute summary statistics of forecast predictions safely."""
    arr = np.asarray(predictions, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n_samples": 0, "status": "INSUFFICIENT_DATA"}
    return {
        "n_samples": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def monitor_model_performance(
    recent_forecasts_df: pd.DataFrame,
    baseline_mae: float,
    baseline_wape_pct: float,
    mae_multiplier: float = 1.50,
    wape_multiplier: float = 1.50,
    bias_warning_pct: float = 5.0,
    min_samples: int = 30,
    unit: str = "kWh",
) -> dict[str, Any]:
    """Monitor recent forecast performance against validation-derived baselines."""
    if recent_forecasts_df.empty or "actual_demand" not in recent_forecasts_df.columns:
        return {
            "status": "INSUFFICIENT_DATA",
            "reason": "No delayed actual observations available yet.",
            "n_samples": 0,
        }

    valid = recent_forecasts_df.dropna(subset=["actual_demand", "predicted_demand"])
    if len(valid) < min_samples:
        return {
            "status": "INSUFFICIENT_DATA",
            "reason": f"Need >= {min_samples} samples with actuals, got {len(valid)}.",
            "n_samples": int(len(valid)),
        }

    metrics = compute_all_metrics(valid["actual_demand"], valid["predicted_demand"], unit=unit)
    pred_dist = summarize_prediction_distribution(valid["predicted_demand"])

    mean_actual = float(np.mean(np.abs(valid["actual_demand"].to_numpy(dtype=np.float64))))
    bias_pct = (abs(metrics["bias"]) / mean_actual * 100.0) if mean_actual > 1e-9 else 0.0

    mae_ratio = metrics["mae"] / max(baseline_mae, 1e-9)
    wape_ratio = (
        (metrics["wape_pct"] / max(baseline_wape_pct, 1e-9))
        if metrics["wape_pct"] is not None
        else 0.0
    )

    reasons: list[str] = []
    if mae_ratio >= mae_multiplier or wape_ratio >= wape_multiplier:
        status = "DEGRADED"
        reasons.append(
            f"Error exceeded baseline multiplier (MAE ratio={mae_ratio:.2f}x, WAPE ratio={wape_ratio:.2f}x)."
        )
    elif bias_pct >= bias_warning_pct:
        status = "WARNING"
        reasons.append(f"Absolute forecast bias ({bias_pct:.2f}% of mean actual) >= {bias_warning_pct}%.")
    else:
        status = "HEALTHY"
        reasons.append("Recent forecast error and bias are within validation baseline tolerances.")

    return {
        "status": status,
        "reasons": reasons,
        "recent_metrics": metrics,
        "prediction_distribution": pred_dist,
        "baseline_comparison": {
            "baseline_mae": round(baseline_mae, 4),
            "baseline_wape_pct": round(baseline_wape_pct, 4),
            "mae_ratio": round(mae_ratio, 4),
            "wape_ratio": round(wape_ratio, 4),
            "abs_bias_pct_of_mean": round(bias_pct, 4),
        },
    }
