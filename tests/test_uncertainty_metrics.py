"""Hand-calculated and edge-case tests for uncertainty metrics."""

from __future__ import annotations

import numpy as np
import pytest

from energicore.uncertainty.uncertainty_metrics import (
    compute_all_uncertainty_metrics,
    compute_interval_score,
    compute_mpiw,
    compute_nmpiw,
    compute_picp,
    compute_pinball_loss,
)


def test_hand_calculated_uncertainty_metrics() -> None:
    y = [100.0, 200.0, 300.0, 400.0]
    lo = [90.0, 190.0, 290.0, 350.0]
    hi = [110.0, 210.0, 295.0, 410.0]  # 300 is outside [290, 295] by 5.0

    assert compute_picp(y, lo, hi) == pytest.approx(0.75)
    assert compute_mpiw(lo, hi) == pytest.approx((20 + 20 + 5 + 60) / 4.0)
    assert compute_nmpiw(lo, hi, y) == pytest.approx(((20 + 20 + 5 + 60) / 4.0) / 300.0)

    # alpha = 0.10 -> penalty on 3rd item = (2 / 0.10) * 5 = 100.0
    expected_is = (20 + 20 + (5 + 100.0) + 60) / 4.0
    assert compute_interval_score(y, lo, hi, alpha=0.10) == pytest.approx(expected_is)

    all_m = compute_all_uncertainty_metrics(y, lo, hi, nominal_coverage=0.90)
    assert all_m["calibration_error"] == pytest.approx(0.15)

    # Pinball loss: tau=0.9, y=100, q=90 -> 0.9 * 10 = 9.0
    assert compute_pinball_loss([100.0], [90.0], tau=0.9) == pytest.approx(9.0)


def test_uncertainty_metrics_edge_cases() -> None:
    assert compute_nmpiw([9.0, 9.0], [11.0, 11.0], [10.0, 10.0]) is None
    with pytest.raises(ValueError, match="Inverted"):
        compute_picp([10.0], [20.0], [15.0])
    with pytest.raises(ValueError, match="non-finite"):
        compute_mpiw([10.0, np.nan], [20.0, 30.0])
