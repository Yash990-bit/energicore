"""Tests for Phase 9.4-9.6 workload features, leakage prevention, forecasting, and evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energicore.telemetry.adapters.synthetic_adapter import SyntheticTelemetryAdapter
from energicore.telemetry.evaluation import evaluate_facility_forecasts
from energicore.telemetry.features import (
    build_telemetry_origin_features,
    compute_safe_pue,
)
from energicore.telemetry.forecasting import (
    WorkloadAwareLightGBMForecaster,
    run_facility_benchmark,
)


def test_compute_safe_pue_and_zero_denominator_rejection() -> None:
    fac = pd.Series([1200.0, 1500.0])
    it = pd.Series([1000.0, 1250.0])
    pue = compute_safe_pue(fac, it)
    assert pue.tolist() == pytest.approx([1.2, 1.2])

    with pytest.raises(ValueError, match="it_power_kw <= 0"):
        compute_safe_pue(fac, pd.Series([1000.0, 0.0]), reject_zero_denominator=True)


def test_telemetry_origin_features_are_strictly_causal() -> None:
    syn_df, _, _ = SyntheticTelemetryAdapter().generate(periods=220, frequency="1h", seed=7)
    origin = pd.Timestamp(syn_df["timestamp"].iloc[180])

    feats_full = build_telemetry_origin_features(syn_df)
    # Perturb future rows (> origin) wildly and verify origin row is identical
    perturbed = syn_df.copy()
    future_mask = perturbed["timestamp"] > origin
    perturbed.loc[future_mask, "facility_power_kw"] = 999999.0
    perturbed.loc[future_mask, "cpu_utilization"] = 100.0
    feats_pert = build_telemetry_origin_features(perturbed)

    pd.testing.assert_series_equal(feats_full.loc[origin], feats_pert.loc[origin])


def test_workload_aware_forecasting_benchmark_and_regime_evaluation() -> None:
    syn_df, _, _ = SyntheticTelemetryAdapter().generate(periods=900, frequency="1h", seed=42)
    res = run_facility_benchmark(syn_df, horizon=24, stride_hours=24)

    assert "workload_aware_lightgbm" in res["models"]
    assert "lightgbm_direct" in res["models"]
    assert "seasonal_naive_24h" in res["models"]
    assert "naive" in res["models"]

    wl_fc = res["forecasts_by_model"]["workload_aware_lightgbm"]
    train_df = syn_df[syn_df["timestamp"] <= pd.Timestamp(res["splits"]["train"]["end"])]
    eval_out = evaluate_facility_forecasts(
        wl_fc,
        syn_df,
        train_df,
        horizons=(1, 6, 12, 24),
        min_regime_samples=12,
    )
    assert set(eval_out["by_horizon"].keys()) == {"1", "6", "12", "24"}
    assert eval_out["peak_magnitude_mae"] is not None
    assert "high_workload" in eval_out["by_workload_regime"]

    # Missing telemetry at origin raises explicit ValueError (no silent bad forecast)
    wl = WorkloadAwareLightGBMForecaster(horizon=24)
    wl.fit(train_df)
    bad_hist = syn_df.iloc[:200].copy()
    bad_hist.loc[bad_hist.index[-1], "it_power_kw"] = np.nan
    with pytest.raises(ValueError, match="Missing required telemetry"):
        wl.predict_horizon(bad_hist, bad_hist["timestamp"].iloc[-1], horizon=24)


def test_facility_benchmark_excludes_missing_and_nonfinite_actuals() -> None:
    syn_df, _, _ = SyntheticTelemetryAdapter().generate(periods=900, frequency="1h", seed=42)
    # Corrupt one test-period actual with NaN and one with Inf
    partial_df = syn_df.copy()
    partial_df.loc[partial_df.index[-10], "facility_power_kw"] = np.nan
    partial_df.loc[partial_df.index[-30], "facility_power_kw"] = np.inf

    res_partial = run_facility_benchmark(partial_df, horizon=24, stride_hours=24)
    wl_res = res_partial["models"]["workload_aware_lightgbm"]
    assert wl_res["status"] == "EVALUATED"
    assert wl_res["excluded_origins"] >= 1
    assert wl_res["valid_origins"] >= 1

    # All test-period actuals missing -> explicit NOT EVALUATED
    all_missing_df = syn_df.copy()
    test_start = pd.Timestamp(res_partial["splits"]["test"]["start"])
    all_missing_df.loc[all_missing_df["timestamp"] >= test_start, "facility_power_kw"] = np.nan
    res_none = run_facility_benchmark(all_missing_df, horizon=24, stride_hours=24)
    assert res_none["models"]["workload_aware_lightgbm"]["status"] == "NOT EVALUATED"
    assert res_none["models"]["workload_aware_lightgbm"]["valid_origins"] == 0


def test_workload_transition_regime_does_not_diff_across_origins() -> None:
    # Construct telemetry with constant CPU (50%) except a +0% actual 1h diff,
    # while origin 1's h=24 target and origin 2's h=1 target are far apart in time
    ts = pd.date_range("2025-01-01", periods=100, freq="1h")
    cpu = np.full(100, 50.0)
    # Give origin 2's h=1 row a gradual 5% step (below 10% threshold)
    # while origin 1's h=24 row had 20% CPU (so cross-origin diff would be |55 - 20| = 35 >= 10!)
    cpu[24] = 20.0
    cpu[49] = 55.0
    tel_df = pd.DataFrame(
        {
            "timestamp": ts,
            "cpu_utilization": cpu,
            "gpu_utilization": np.full(100, 30.0),
            "ambient_temperature_c": np.full(100, 22.0),
            "facility_power_kw": np.full(100, 1500.0),
        }
    )
    train_df = tel_df.iloc[:40].copy()

    # Only include two rows in forecasts_df: origin1 h=24 (ts[24], cpu=20) and origin2 h=1 (ts[49], cpu=55)
    fc_df = pd.DataFrame(
        {
            "forecast_origin": [ts[0], ts[48]],
            "target_timestamp": [ts[24], ts[49]],
            "horizon": [24, 1],
            "actual_demand": [1500.0, 1500.0],
            "predicted_demand": [1500.0, 1500.0],
        }
    )
    out = evaluate_facility_forecasts(fc_df, tel_df, train_df, min_regime_samples=1)
    # True 1h delta at ts[24] is |20 - 50| = 30 (>=10), and at ts[49] is |55 - 50| = 5 (<10)
    # So only 1 sample (ts[24]) is a true workload transition, NOT ts[49]!
    assert out["by_workload_regime"]["workload_transition"]["n_samples"] == 1
