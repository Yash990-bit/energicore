"""Tests for finite-sample split-conformal quantile calculation."""

from __future__ import annotations

import numpy as np
import pytest

from energicore.uncertainty.conformal import compute_finite_sample_conformal_quantile


def test_finite_sample_conformal_quantile_exact() -> None:
    # n = 9, coverage = 0.90 -> k = ceil(10 * 0.90) = 9 -> sorted[8] = 90.0
    residuals = [50.0, 10.0, 90.0, 30.0, 70.0, 20.0, 80.0, 40.0, 60.0]
    q90 = compute_finite_sample_conformal_quantile(residuals, coverage=0.90)
    assert q90 == pytest.approx(90.0)

    # n = 9, coverage = 0.80 -> k = ceil(10 * 0.80) = 8 -> sorted[7] = 80.0
    q80 = compute_finite_sample_conformal_quantile(residuals, coverage=0.80)
    assert q80 == pytest.approx(80.0)


def test_conformal_quantile_edge_cases() -> None:
    with pytest.raises(ValueError, match="empty"):
        compute_finite_sample_conformal_quantile([], coverage=0.90)
    with pytest.raises(ValueError, match="non-finite"):
        compute_finite_sample_conformal_quantile([1.0, np.nan], coverage=0.90)
    with pytest.raises(ValueError, match="non-negative"):
        compute_finite_sample_conformal_quantile([1.0, -0.5], coverage=0.90)
    with pytest.raises(ValueError, match="strictly in"):
        compute_finite_sample_conformal_quantile([1.0, 2.0], coverage=1.0)
    with pytest.raises(ValueError, match="Insufficient calibration samples"):
        compute_finite_sample_conformal_quantile([1.0, 2.0], coverage=0.90, min_samples=5)
