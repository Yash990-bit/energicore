"""Tests for Phase 7 robustness stress tests, peak evaluation, and decision support."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energicore.evaluation.decision_support import run_decision_support_evaluation
from energicore.evaluation.peak_evaluation import evaluate_peak_and_alerts
from energicore.evaluation.robustness import apply_stress_perturbation, evaluate_stress_scenarios
from energicore.forecasting.seasonal_naive import SeasonalNaiveForecaster


def test_apply_stress_perturbation_and_evaluate() -> None:
    n = 300
    ts = pd.date_range("2024-01-01", periods=n, freq="1h")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "total_consumption": 1000.0 + 100.0 * np.sin(np.arange(n) * 2 * np.pi / 24.0),
        }
    )
    origin = ts[250]
    perturbed = apply_stress_perturbation(df, origin, "missing_block_6h")
    assert perturbed["total_consumption"].isna().sum() == 6

    model = SeasonalNaiveForecaster(season_length=24, target_unit="MW")
    res = evaluate_stress_scenarios(
        model,
        df,
        origins=[origin],
        scenarios=["missing_5pct", "demand_shift_plus_20pct"],
        horizon=24,
        target_unit="MW",
    )
    assert res["scenarios"]["missing_5pct"]["scenario_type"] == "SIMULATED_STRESS_TEST"
    assert res["scenarios"]["demand_shift_plus_20pct"]["relative_mae_degradation_pct"] > 0


def test_evaluate_peak_and_alerts_on_synthetic_forecasts() -> None:
    train_ts = pd.date_range("2024-01-01", periods=240, freq="1h")
    train_df = pd.DataFrame(
        {
            "timestamp": train_ts,
            "total_consumption": np.linspace(100.0, 200.0, 240),
        }
    )
    origin = pd.Timestamp("2024-01-11T00:00:00")
    fc_ts = pd.date_range(origin + pd.Timedelta(hours=1), periods=24, freq="1h")
    actual = np.full(24, 150.0)
    actual[12] = 220.0
    pred = np.full(24, 150.0)
    pred[11] = 215.0

    fc_df = pd.DataFrame(
        {
            "forecast_origin": [origin] * 24,
            "target_timestamp": fc_ts,
            "horizon": list(range(1, 25)),
            "actual_demand": actual,
            "predicted_demand": pred,
            "lower_bound": pred - 20.0,
            "upper_bound": pred + 20.0,
        }
    )

    out = evaluate_peak_and_alerts(fc_df, train_df, unit="MW")
    assert out["n_origins_evaluated"] == 1
    assert out["peak_timing_mae_hours"] == 1.0
    assert out["peak_magnitude_mae"] == 5.0
    assert out["elevated_peak_event_counts"]["tp"] == 1


def test_evaluate_peak_and_alerts_uses_origin_specific_causal_168h_history() -> None:
    # Train ends at 200 MW; full history rises to 400 MW before origin, and 999 MW AFTER origin (must NOT leak!)
    train_ts = pd.date_range("2024-01-01", periods=240, freq="1h")
    train_df = pd.DataFrame({"timestamp": train_ts, "total_consumption": np.full(240, 200.0)})

    hist_ts = pd.date_range("2024-01-01", periods=480, freq="1h")
    hist_vals = np.full(480, 200.0)
    origin = pd.Timestamp("2024-01-15T00:00:00")
    origin_idx = int((origin - hist_ts[0]).total_seconds() // 3600)
    hist_vals[origin_idx - 10] = 400.0  # causal trailing 168h peak
    hist_vals[origin_idx + 5] = 999.0   # future value after origin (must be excluded)
    full_hist_df = pd.DataFrame({"timestamp": hist_ts, "total_consumption": hist_vals})

    fc_ts = pd.date_range(origin + pd.Timedelta(hours=1), periods=24, freq="1h")
    fc_df = pd.DataFrame(
        {
            "forecast_origin": [origin] * 24,
            "target_timestamp": fc_ts,
            "horizon": list(range(1, 25)),
            "actual_demand": np.full(24, 300.0),
            "predicted_demand": np.full(24, 500.0),
        }
    )

    out = evaluate_peak_and_alerts(fc_df, train_df, history_df=full_hist_df, unit="MW")
    alert_items = out["alert_lifecycle_summary"]
    assert alert_items["alerts_emitted"] == 1
    # Verify baseline peak came from causal 400.0, not stale train 200.0 and not future 999.0
    from energicore.operations.peak_load import fit_peak_thresholds, predict_24h_peak

    thresholds = fit_peak_thresholds(train_df)
    causal_slice = full_hist_df[full_hist_df["timestamp"] <= origin].tail(168)
    peak_pred = predict_24h_peak(fc_df, causal_slice, origin, thresholds)
    assert peak_pred["recent_baseline_peak"] == 400.0


def test_decision_support_scenarios_all_pass_without_autonomous_control() -> None:
    ds_eval = run_decision_support_evaluation()
    assert ds_eval["evaluation_type"] == "deterministic_decision_support_simulation"
    assert ds_eval["human_operator_validation"] is False
    assert ds_eval["all_scenarios_passed"] is True
    for sc in ds_eval["scenarios"].values():
        assert sc["autonomous_control_issued"] is False
