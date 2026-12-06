"""Tests for evaluation metrics and safe zero-denominator handling."""

from __future__ import annotations

import numpy as np
import pytest

from energicore.evaluation.metrics import (
    compute_all_metrics,
    compute_bias,
    compute_mae,
    compute_rmse,
    compute_wape,
)


def test_metrics_exact_values() -> None:
    y_true = [100.0, 200.0, 300.0]
    y_pred = [110.0, 190.0, 300.0]
    assert compute_mae(y_true, y_pred) == pytest.approx(20.0 / 3.0)
    assert compute_rmse(y_true, y_pred) == pytest.approx(np.sqrt(200.0 / 3.0))
    assert compute_wape(y_true, y_pred) == pytest.approx(20.0 / 600.0 * 100.0)
    assert compute_bias(y_true, y_pred) == pytest.approx(0.0)

    all_m = compute_all_metrics(y_true, y_pred, unit="kWh")
    assert all_m["n_samples"] == 3
    assert all_m["unit"] == "kWh"


def test_wape_zero_denominator_returns_none() -> None:
    assert compute_wape([0.0, 0.0], [1.0, 2.0]) is None


def test_metrics_reject_mismatched_or_nonfinite() -> None:
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_mae([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="non-finite"):
        compute_rmse([1.0, np.nan], [1.0, 2.0])
