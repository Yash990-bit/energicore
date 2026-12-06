"""Calibration-fitted uncertainty risk assessment (distinct from demand peak risk)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from energicore.uncertainty.prediction_intervals import apply_conformal_intervals
from energicore.uncertainty.schemas import CalibrationArtifact


@dataclass(frozen=True)
class UncertaintyRiskThresholds:
    """Relative interval width thresholds (%) fitted strictly on calibration forecasts."""

    moderate_rel_width_pct: float
    high_rel_width_pct: float
    critical_rel_width_pct: float
    fitted_on: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_uncertainty_risk_thresholds(
    calibration_df: pd.DataFrame,
    artifact: CalibrationArtifact,
    coverage: float = 0.90,
    width_quantiles: tuple[float, float, float] = (0.50, 0.80, 0.95),
) -> UncertaintyRiskThresholds:
    """Fit relative interval width thresholds from calibration-period intervals only."""
    sub = calibration_df[calibration_df["model_name"] == artifact.model_name]
    iv = apply_conformal_intervals(sub, artifact, coverage=coverage, nonnegative=True)
    denom = np.maximum(np.abs(iv["predicted_demand"].to_numpy(dtype=np.float64)), 1.0)
    rel_widths = (iv["interval_width"].to_numpy(dtype=np.float64) / denom) * 100.0

    # Group by origin so thresholds reflect 24h forecast-origin mean relative width
    iv_tmp = pd.DataFrame(
        {"forecast_origin": iv["forecast_origin"].values, "rel_width_pct": rel_widths}
    )
    origin_means = iv_tmp.groupby("forecast_origin")["rel_width_pct"].mean()
    q_m, q_h, q_c = width_quantiles
    return UncertaintyRiskThresholds(
        moderate_rel_width_pct=round(float(origin_means.quantile(q_m)), 4),
        high_rel_width_pct=round(float(origin_means.quantile(q_h)), 4),
        critical_rel_width_pct=round(float(origin_means.quantile(q_c)), 4),
        fitted_on=f"{artifact.calibration_split}_rel_width_q({q_m},{q_h},{q_c})",
    )


def assess_forecast_uncertainty_risk(
    interval_df: pd.DataFrame,
    artifact: CalibrationArtifact,
    thresholds: UncertaintyRiskThresholds | None = None,
) -> dict[str, Any]:
    """Classify forecast uncertainty risk (LOW..CRITICAL) with deterministic explanations."""
    widths = interval_df["interval_width"].to_numpy(dtype=np.float64)
    preds = np.maximum(np.abs(interval_df["predicted_demand"].to_numpy(dtype=np.float64)), 1.0)
    mean_width = float(np.mean(widths))
    mean_rel_pct = float(np.mean(widths / preds * 100.0))

    idx_max = int(np.argmax(widths))
    idx_min = int(np.argmin(widths))
    max_h = int(interval_df["horizon"].iloc[idx_max])
    min_h = int(interval_df["horizon"].iloc[idx_min])
    max_w = float(widths[idx_max])
    min_w = float(widths[idx_min])

    min_cal_n = min(artifact.sample_counts_by_horizon.values()) if artifact.sample_counts_by_horizon else 0
    cal_sufficient = min_cal_n >= artifact.min_samples_per_horizon

    if not cal_sufficient:
        risk_level = "HIGH"
    elif thresholds is not None:
        if mean_rel_pct >= thresholds.critical_rel_width_pct:
            risk_level = "CRITICAL"
        elif mean_rel_pct >= thresholds.high_rel_width_pct:
            risk_level = "HIGH"
        elif mean_rel_pct >= thresholds.moderate_rel_width_pct:
            risk_level = "MODERATE"
        else:
            risk_level = "LOW"
    else:
        risk_level = "MODERATE"

    explanations = [
        (
            f"Calibration sample is sufficient (min {min_cal_n} residuals/horizon >= {artifact.min_samples_per_horizon})."
            if cal_sufficient
            else f"Calibration sample is insufficient (min {min_cal_n} < {artifact.min_samples_per_horizon}); treat intervals cautiously."
        ),
        f"Highest uncertainty at horizon +{max_h}h (width={max_w:,.1f} {artifact.target_unit}); lowest at +{min_h}h (width={min_w:,.1f} {artifact.target_unit}).",
    ]
    if thresholds is not None:
        explanations.append(
            f"Mean relative interval width ({mean_rel_pct:.2f}%) classified as {risk_level} "
            f"against calibration thresholds (moderate={thresholds.moderate_rel_width_pct:.2f}%, "
            f"high={thresholds.high_rel_width_pct:.2f}%, critical={thresholds.critical_rel_width_pct:.2f}%)."
        )

    return {
        "uncertainty_risk_level": risk_level,
        "mean_interval_width": round(mean_width, 4),
        "mean_relative_width_pct": round(mean_rel_pct, 4),
        "max_uncertainty_horizon": max_h,
        "max_uncertainty_width": round(max_w, 4),
        "min_uncertainty_horizon": min_h,
        "min_uncertainty_width": round(min_w, 4),
        "calibration_sample_sufficient": cal_sufficient,
        "min_calibration_samples": int(min_cal_n),
        "explanations": explanations,
    }
