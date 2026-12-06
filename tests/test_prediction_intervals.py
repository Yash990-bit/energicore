"""Tests for conformal prediction interval generation and nonnegative clipping."""

from __future__ import annotations

import pandas as pd
import pytest

from energicore.uncertainty.prediction_intervals import apply_conformal_intervals
from energicore.uncertainty.schemas import CalibrationArtifact


def test_apply_conformal_intervals_and_clipping() -> None:
    art = CalibrationArtifact(
        model_name="naive",
        model_version="1.0.0",
        target_unit="kWh",
        calibration_method="split_conformal_absolute_residual",
        quantile_method="finite_sample_conformal",
        calibration_split="validation",
        calibration_start="2014-01-01T00:00:00",
        calibration_end="2014-02-01T00:00:00",
        calibration_origins=30,
        horizon=2,
        min_samples_per_horizon=10,
        coverage_levels=[0.90],
        quantiles_by_coverage={"0.90": {"1": 50.0, "2": 100.0}},
        sample_counts_by_horizon={"1": 30, "2": 30},
        created_at="2026-01-01T00:00:00Z",
    )
    fc = pd.DataFrame(
        {
            "horizon": [1, 2],
            "predicted_demand": [30.0, 200.0],  # h=1 clipped at 0.0
        }
    )
    iv = apply_conformal_intervals(fc, art, coverage=0.90, nonnegative=True)
    assert iv["lower_bound"].iloc[0] == pytest.approx(0.0)
    assert iv["upper_bound"].iloc[0] == pytest.approx(80.0)
    assert iv["interval_width"].iloc[0] == pytest.approx(80.0)
    assert iv["lower_bound"].iloc[1] == pytest.approx(100.0)
    assert iv["upper_bound"].iloc[1] == pytest.approx(300.0)

    with pytest.raises(ValueError, match="Unsupported coverage"):
        apply_conformal_intervals(fc, art, coverage=0.50)
