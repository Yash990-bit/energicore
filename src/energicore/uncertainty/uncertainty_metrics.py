"""Uncertainty quantification evaluation metrics (PICP, MPIW, NMPIW, Interval Score, Pinball)."""

from __future__ import annotations

from typing import Any

import numpy as np


def _validate_interval_arrays(
    y_true: Any,
    lower: Any,
    upper: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()

    if not (yt.shape == lo.shape == hi.shape):
        raise ValueError(
            f"Shape mismatch: y_true={yt.shape}, lower={lo.shape}, upper={hi.shape}."
        )
    if yt.size == 0:
        raise ValueError("Cannot compute uncertainty metrics on empty arrays.")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError("Inputs contain non-finite (NaN or Inf) values.")
    if np.any(lo > hi):
        raise ValueError("Inverted prediction interval detected: lower > upper.")
    return yt, lo, hi


def compute_picp(y_true: Any, lower: Any, upper: Any) -> float:
    """Prediction Interval Coverage Probability (fraction of actuals within [lower, upper])."""
    yt, lo, hi = _validate_interval_arrays(y_true, lower, upper)
    covered = (yt >= lo) & (yt <= hi)
    return float(np.mean(covered))


def compute_mpiw(lower: Any, upper: Any) -> float:
    """Mean Prediction Interval Width."""
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    if lo.shape != hi.shape or lo.size == 0:
        raise ValueError("Invalid or empty lower/upper arrays.")
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError("lower/upper contain non-finite values.")
    if np.any(lo > hi):
        raise ValueError("Inverted prediction interval detected: lower > upper.")
    return float(np.mean(hi - lo))


def compute_nmpiw(lower: Any, upper: Any, y_true: Any, eps: float = 1e-9) -> float | None:
    """Normalized Mean Prediction Interval Width (MPIW / (max(y_true) - min(y_true)))."""
    yt, lo, hi = _validate_interval_arrays(y_true, lower, upper)
    y_range = float(np.max(yt) - np.min(yt))
    if y_range <= eps:
        return None
    return float(np.mean(hi - lo) / y_range)


def compute_interval_score(
    y_true: Any,
    lower: Any,
    upper: Any,
    alpha: float,
) -> float:
    """Winkler / Interval Score at miscoverage rate alpha = 1 - nominal_coverage (lower is better)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be strictly in (0, 1), got {alpha}.")
    yt, lo, hi = _validate_interval_arrays(y_true, lower, upper)
    width = hi - lo
    below_pen = (2.0 / alpha) * np.maximum(0.0, lo - yt)
    above_pen = (2.0 / alpha) * np.maximum(0.0, yt - hi)
    return float(np.mean(width + below_pen + above_pen))


def compute_pinball_loss(y_true: Any, y_pred_quantile: Any, tau: float) -> float:
    """Pinball (quantile) loss for quantile tau in (0, 1)."""
    if not (0.0 < tau < 1.0):
        raise ValueError(f"Quantile tau must be strictly in (0, 1), got {tau}.")
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yq = np.asarray(y_pred_quantile, dtype=np.float64).ravel()
    if yt.shape != yq.shape or yt.size == 0:
        raise ValueError("Shape mismatch or empty arrays for pinball loss.")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yq))):
        raise ValueError("Non-finite values in pinball loss inputs.")
    diff = yt - yq
    return float(np.mean(np.where(diff >= 0.0, tau * diff, (tau - 1.0) * diff)))


def compute_all_uncertainty_metrics(
    y_true: Any,
    lower: Any,
    upper: Any,
    nominal_coverage: float,
    unit: str = "kWh",
) -> dict[str, Any]:
    """Compute PICP, MPIW, NMPIW, Interval Score, and Calibration Error."""
    yt, lo, hi = _validate_interval_arrays(y_true, lower, upper)
    picp = compute_picp(yt, lo, hi)
    mpiw = compute_mpiw(lo, hi)
    nmpiw = compute_nmpiw(lo, hi, yt)
    alpha = 1.0 - float(nominal_coverage)
    iscore = compute_interval_score(yt, lo, hi, alpha=alpha)
    cal_err = abs(picp - float(nominal_coverage))
    return {
        "n_samples": int(yt.size),
        "unit": unit,
        "nominal_coverage": float(nominal_coverage),
        "picp": round(picp, 4),
        "calibration_error": round(cal_err, 4),
        "mpiw": round(mpiw, 4),
        "nmpiw": round(nmpiw, 4) if nmpiw is not None else None,
        "interval_score": round(iscore, 4),
    }
