"""Finite-sample split-conformal quantile estimation for time-series horizons."""

from __future__ import annotations

import math

import numpy as np


def compute_finite_sample_conformal_quantile(
    residuals: np.ndarray | list[float],
    coverage: float,
    min_samples: int = 1,
) -> float:
    """Compute the finite-sample split-conformal quantile Q_{1-alpha} of |y - y_hat|.

    Uses the standard finite-sample conformal rank:
        k = ceil((n + 1) * coverage)
    clipped to [1, n], returning the k-th order statistic (1-indexed).
    For coverage = 1 - alpha, this guarantees >= 1 - alpha marginal coverage
    under exchangeability and avoids optimistic linear interpolation.
    """
    if not (0.0 < coverage < 1.0):
        raise ValueError(f"Coverage level must be strictly in (0, 1), got {coverage}.")

    arr = np.asarray(residuals, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("Cannot compute conformal quantile on empty residuals.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Calibration residuals contain non-finite (NaN or Inf) values.")
    if np.any(arr < 0.0):
        raise ValueError("Absolute calibration residuals must be non-negative.")

    n = int(arr.size)
    if n < min_samples:
        raise ValueError(
            f"Insufficient calibration samples: got {n}, required min_samples={min_samples}."
        )

    sorted_res = np.sort(arr)
    k = int(math.ceil((n + 1) * coverage))
    k = max(1, min(k, n))
    return float(sorted_res[k - 1])
