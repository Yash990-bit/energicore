"""Generate calibrated prediction intervals from point forecasts and conformal artifacts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energicore.uncertainty.schemas import CalibrationArtifact


def apply_conformal_intervals(
    forecast_df: pd.DataFrame,
    artifact: CalibrationArtifact,
    coverage: float = 0.90,
    nonnegative: bool = True,
) -> pd.DataFrame:
    """Attach lower/upper prediction bounds and interval widths to a forecast DataFrame."""
    cov_key = f"{coverage:.2f}"
    if cov_key not in artifact.quantiles_by_coverage:
        supported = sorted(artifact.quantiles_by_coverage.keys())
        raise ValueError(
            f"Unsupported coverage={coverage} for model '{artifact.model_name}'. "
            f"Supported levels: {supported}."
        )

    if forecast_df.empty:
        raise ValueError("Cannot generate prediction intervals for empty forecast_df.")

    q_map = artifact.quantiles_by_coverage[cov_key]
    df = forecast_df.copy()

    horizons = df["horizon"].astype(int).tolist()
    q_vals = []
    cal_counts = []
    for h in horizons:
        h_key = str(h)
        if h_key not in q_map:
            raise KeyError(
                f"Horizon {h} missing from calibration artifact for '{artifact.model_name}'."
            )
        q_vals.append(float(q_map[h_key]))
        cal_counts.append(int(artifact.sample_counts_by_horizon.get(h_key, 0)))

    preds = df["predicted_demand"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(preds)):
        raise ValueError("Point forecast contains non-finite values.")

    q_arr = np.asarray(q_vals, dtype=np.float64)
    lower = preds - q_arr
    if nonnegative:
        lower = np.maximum(0.0, lower)
    upper = preds + q_arr

    df["lower_bound"] = np.round(lower, 4)
    df["upper_bound"] = np.round(upper, 4)
    df["interval_width"] = np.round(upper - lower, 4)
    df["confidence_level"] = float(coverage)
    df["conformal_quantile"] = np.round(q_arr, 4)
    df["calibration_samples"] = cal_counts
    return df
