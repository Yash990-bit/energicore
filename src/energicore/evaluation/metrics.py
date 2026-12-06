"""Forecasting evaluation metrics with strict input validation and safe zero handling."""

from __future__ import annotations

from typing import Any

import numpy as np


def _validate_arrays(y_true: Any, y_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim != 1 or yp.ndim != 1:
        yt = yt.ravel()
        yp = yp.ravel()
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(
            f"Length mismatch: y_true has {yt.shape[0]} elements, y_pred has {yp.shape[0]}."
        )
    if yt.shape[0] == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    if not np.all(np.isfinite(yt)):
        raise ValueError("y_true contains non-finite (NaN or Inf) values.")
    if not np.all(np.isfinite(yp)):
        raise ValueError("y_pred contains non-finite (NaN or Inf) values.")
    return yt, yp


def compute_mae(y_true: Any, y_pred: Any) -> float:
    """Mean Absolute Error."""
    yt, yp = _validate_arrays(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp)))


def compute_rmse(y_true: Any, y_pred: Any) -> float:
    """Root Mean Squared Error."""
    yt, yp = _validate_arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def compute_wape(y_true: Any, y_pred: Any, eps: float = 1e-9) -> float | None:
    """Weighted Absolute Percentage Error (returns None if sum(|y_true|) <= eps)."""
    yt, yp = _validate_arrays(y_true, y_pred)
    denom = float(np.sum(np.abs(yt)))
    if denom <= eps:
        return None
    return float(np.sum(np.abs(yt - yp)) / denom * 100.0)


def compute_smape(y_true: Any, y_pred: Any, eps: float = 1e-9) -> float | None:
    """Symmetric Mean Absolute Percentage Error (0–200% scale; skips/guards near-zero pairs)."""
    yt, yp = _validate_arrays(y_true, y_pred)
    denom = (np.abs(yt) + np.abs(yp)) / 2.0
    valid = denom > eps
    if not np.any(valid):
        return None
    return float(np.mean(np.abs(yt[valid] - yp[valid]) / denom[valid]) * 100.0)


def compute_bias(y_true: Any, y_pred: Any) -> float:
    """Mean Forecast Bias (mean(y_pred - y_true)); positive means over-prediction."""
    yt, yp = _validate_arrays(y_true, y_pred)
    return float(np.mean(yp - yt))


def compute_all_metrics(
    y_true: Any,
    y_pred: Any,
    unit: str = "kWh",
) -> dict[str, Any]:
    """Compute all standard forecasting metrics with sample count and unit metadata."""
    yt, yp = _validate_arrays(y_true, y_pred)
    wape_val = compute_wape(yt, yp)
    smape_val = compute_smape(yt, yp)
    return {
        "n_samples": int(yt.shape[0]),
        "unit": unit,
        "mae": round(compute_mae(yt, yp), 4),
        "rmse": round(compute_rmse(yt, yp), 4),
        "wape_pct": round(wape_val, 4) if wape_val is not None else None,
        "smape_pct": round(smape_val, 4) if smape_val is not None else None,
        "bias": round(compute_bias(yt, yp), 4),
    }
