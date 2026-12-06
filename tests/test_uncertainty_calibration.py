"""Tests for horizon-specific calibration, leakage prevention, and persistence."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from energicore.uncertainty.calibration import (
    fit_horizon_conformal_calibration,
    load_calibration_artifact,
    save_calibration_artifact,
)


def _make_cal_df(n_origins: int = 40, horizons: int = 4) -> pd.DataFrame:
    rows = []
    base = pd.Timestamp("2014-01-01 00:00:00")
    for o in range(n_origins):
        origin = base + pd.Timedelta(hours=o * 24)
        for h in range(1, horizons + 1):
            rows.append(
                {
                    "forecast_origin": origin,
                    "target_timestamp": origin + pd.Timedelta(hours=h),
                    "horizon": h,
                    "actual_demand": 100.0 + float(h * 10),
                    "predicted_demand": 100.0,
                    "model_name": "lightgbm_direct",
                    "model_version": "lgb-4.7.0",
                    "target_unit": "kWh",
                }
            )
    return pd.DataFrame(rows)


def test_horizon_specific_calibration_and_roundtrip(tmp_path: Path) -> None:
    cal_df = _make_cal_df(n_origins=40, horizons=4)
    test_start = cal_df["target_timestamp"].max() + pd.Timedelta(hours=1)

    art = fit_horizon_conformal_calibration(
        cal_df,
        model_name="lightgbm_direct",
        coverage_levels=(0.80, 0.90),
        horizon=4,
        min_samples_per_horizon=30,
        test_start_timestamp=test_start,
    )
    assert art.quantiles_by_coverage["0.90"]["1"] == pytest.approx(10.0)
    assert art.quantiles_by_coverage["0.90"]["4"] == pytest.approx(40.0)

    save_calibration_artifact(art, tmp_path)
    loaded = load_calibration_artifact("lightgbm_direct", tmp_path)
    assert loaded.quantiles_by_coverage == art.quantiles_by_coverage


def test_calibration_rejects_test_leakage() -> None:
    cal_df = _make_cal_df(n_origins=35, horizons=2)
    # test_start overlaps calibration target timestamps -> must fail
    bad_test_start = cal_df["target_timestamp"].max()
    with pytest.raises(ValueError, match="Calibration leakage detected"):
        fit_horizon_conformal_calibration(
            cal_df,
            model_name="lightgbm_direct",
            horizon=2,
            min_samples_per_horizon=30,
            test_start_timestamp=bad_test_start,
        )
