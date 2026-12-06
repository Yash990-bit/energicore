"""Tests for Phase 7 chronological splitting, MASE/RMSSE, breakdowns, and block bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energicore.evaluation.external_validation import (
    build_chronological_splits,
    compute_mase,
    compute_regime_and_time_breakdowns,
    compute_rmsse,
    paired_block_bootstrap,
)


def test_build_chronological_splits_enforces_horizon_gaps() -> None:
    n = 1000
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2023-01-01", periods=n, freq="1h"),
            "demand": np.linspace(100.0, 200.0, n),
        }
    )
    splits = build_chronological_splits(df, horizon_gap_hours=24)
    assert splits["temporal_leakage_verified"] is True
    assert pd.Timestamp(splits["validation"]["start"]) > pd.Timestamp(splits["train"]["end"])
    assert pd.Timestamp(splits["calibration"]["start"]) > pd.Timestamp(splits["validation"]["end"])
    assert pd.Timestamp(splits["test"]["start"]) > pd.Timestamp(splits["calibration"]["end"])


def test_compute_mase_and_rmsse_exact_and_zero_guard() -> None:
    insample = np.tile([10.0, 20.0], 20)
    y_true = np.array([12.0, 22.0, 12.0, 22.0])
    y_pred = np.array([11.0, 21.0, 11.0, 21.0])

    # Seasonal naive diff on period 2 is 0 -> returns None safely
    assert compute_mase(y_true, y_pred, insample, seasonality=2) is None
    assert compute_rmsse(y_true, y_pred, insample, seasonality=2) is None

    insample_var = np.arange(1.0, 60.0)
    mase = compute_mase(y_true, y_pred, insample_var, seasonality=24)
    rmsse = compute_rmsse(y_true, y_pred, insample_var, seasonality=24)
    assert mase == pytest.approx(1.0 / 24.0)
    assert rmsse == pytest.approx(1.0 / 24.0)


def test_paired_block_bootstrap_detects_clear_difference() -> None:
    err_a = np.full(240, 5.0)
    err_b = np.full(240, 15.0)
    res = paired_block_bootstrap(err_a, err_b, block_size=24, n_boot=200, seed=42)
    assert res["status"] == "OK"
    assert res["mean_mae_diff_a_minus_b"] == pytest.approx(-10.0)
    assert res["a_better_than_b_strictly"] is True
    assert res["b_better_than_a_strictly"] is False


def test_compute_regime_and_time_breakdowns() -> None:
    df = pd.DataFrame(
        {
            "target_timestamp": pd.date_range("2024-01-01", periods=48, freq="1h"),
            "actual_demand": np.linspace(100.0, 500.0, 48),
            "predicted_demand": np.linspace(105.0, 490.0, 48),
        }
    )
    out = compute_regime_and_time_breakdowns(df, train_q25=180.0, train_q75=350.0, train_q90=430.0)
    assert set(out["by_demand_regime"].keys()) == {"LOW", "NORMAL", "HIGH", "EXTREME"}
    assert "winter" in out["by_season"]
