"""Tests for Phase 8.4-8.6 drift events, delayed quality, safe fallback, and decision review."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energicore.forecasting.base import BaseForecaster
from energicore.forecasting.seasonal_naive import SeasonalNaiveForecaster
from energicore.operations.decision_review import DecisionReviewStore, OperatorAction
from energicore.operations.drift_monitor import DriftEventStore, DriftSeverity, evaluate_delayed_actuals
from energicore.operations.fallback_policy import FallbackPolicyManager


class _BrokenForecaster(BaseForecaster):
    model_name = "broken_model"

    def predict_horizon(self, history_df, origin_timestamp, horizon=24, **kwargs):
        raise RuntimeError("Simulated inference crash")


class _NanForecaster(BaseForecaster):
    model_name = "nan_model"

    def predict_horizon(self, history_df, origin_timestamp, horizon=24, **kwargs):
        return pd.DataFrame(
            {
                "forecast_origin": [origin_timestamp] * horizon,
                "target_timestamp": pd.date_range(origin_timestamp + pd.Timedelta(hours=1), periods=horizon, freq="1h"),
                "horizon": list(range(1, horizon + 1)),
                "predicted_demand": [np.nan] * horizon,
                "model_name": self.model_name,
                "model_version": "1.0.0",
                "target_unit": "MW",
            }
        )


def test_drift_event_store_and_delayed_actuals(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    ref = pd.DataFrame({"demand": rng.normal(50000.0, 2000.0, size=200)})
    shifted = pd.DataFrame({"demand": rng.normal(65000.0, 2000.0, size=200)})

    store = DriftEventStore(tmp_path / "drift_events.json")
    ev = store.evaluate_and_record(
        reference_df=ref,
        current_df=shifted,
        columns=["demand"],
        dataset_id="opsd_de_load",
        model_id="lightgbm_direct",
        reference_window="2020-01",
        current_window="2020-09",
    )
    assert ev.severity in {DriftSeverity.DRIFT_DETECTED.value, DriftSeverity.CRITICAL.value}
    assert ev.auto_retrain_triggered is False
    assert ev.drift_implies_model_failure is False
    assert len(store.list_events()) == 1

    # Delayed actuals only evaluate realized timestamps <= as_of
    fc_ts = pd.date_range("2025-01-01T01:00:00", periods=4, freq="1h")
    fc_df = pd.DataFrame({"target_timestamp": fc_ts, "predicted_demand": [100.0, 100.0, 100.0, 100.0]})
    act_df = pd.DataFrame({"timestamp": fc_ts, "demand": [110.0, 90.0, 500.0, 500.0]})

    q = evaluate_delayed_actuals(fc_df, act_df, as_of=pd.Timestamp("2025-01-01T02:00:00"))
    assert q["status"] == "EVALUATED"
    assert q["n_matched"] == 2
    assert q["mae"] == pytest.approx(10.0)


def test_fallback_policy_applies_fallback_and_handles_safe_failure(tmp_path: Path) -> None:
    ts = pd.date_range("2025-01-01", periods=72, freq="1h")
    df = pd.DataFrame({"timestamp": ts, "demand": np.full(72, 42000.0)})
    origin = ts[-1]

    mgr = FallbackPolicyManager(
        policy_name="validated_hierarchy_v1",
        preferred_models=["broken_model", "seasonal_naive_24h"],
        events_path=tmp_path / "fallback_events.json",
    )

    res = mgr.execute_with_fallback(
        run_id="run_1",
        primary_model_id="broken_model",
        model_factories={
            "broken_model": lambda: _BrokenForecaster(),
            "seasonal_naive_24h": lambda: SeasonalNaiveForecaster(season_length=24, target_unit="MW"),
        },
        history_df=df,
        origin_timestamp=origin,
        horizon=24,
    )
    assert res["status"] == "FALLBACK_APPLIED"
    assert res["selected_model"] == "seasonal_naive_24h"
    assert res["fallback_event"]["graceful_recovery"] is False

    # All models fail (including NaN rejection) -> SAFE_FAILURE
    res_fail = mgr.execute_with_fallback(
        run_id="run_2",
        primary_model_id="nan_model",
        model_factories={"nan_model": lambda: _NanForecaster()},
        history_df=df,
        origin_timestamp=origin,
        horizon=24,
    )
    assert res_fail["status"] == "SAFE_FAILURE"
    assert res_fail["forecast_df"] is None
    assert res_fail["fallback_event"]["output_generated"] is False
    assert res_fail["fallback_event"]["graceful_recovery"] is False


def test_decision_review_rejects_invalid_forecasts_and_tracks_operator_actions(tmp_path: Path) -> None:
    store = DecisionReviewStore(tmp_path / "decision_reviews.json")
    origin = pd.Timestamp("2025-01-01T00:00:00")
    bad_df = pd.DataFrame(
        {
            "forecast_origin": [origin] * 2,
            "target_timestamp": pd.date_range(origin + pd.Timedelta(hours=1), periods=2, freq="1h"),
            "horizon": [1, 2],
            "predicted_demand": [100.0, np.nan],
            "model_name": ["m"] * 2,
            "model_version": ["1.0"] * 2,
            "target_unit": ["MW"] * 2,
        }
    )
    with pytest.raises(ValueError):
        store.create_review_item("run_bad", "ds", "m", bad_df, "HIGH")

    good_df = bad_df.copy()
    good_df["predicted_demand"] = [45000.0, 52000.0]
    rev = store.create_review_item(
        run_id="run_ok",
        dataset_id="opsd_de_load",
        model_id="lightgbm_direct",
        forecast_df=good_df,
        peak_risk_level="HIGH",
        calibration_status="VALIDATED",
        empirical_picp=0.8221,
        nominal_coverage=0.90,
    )
    assert rev.undercoverage_warning is True
    assert rev.autonomous_control_issued is False

    approved = store.record_operator_action(
        rev.review_id,
        operator_id="op_123",
        action=OperatorAction.APPROVED,
        notes="Reviewed 82.21% empirical coverage caveat.",
    )
    assert approved.status == OperatorAction.APPROVED.value
    assert approved.operator_id == "op_123"
    assert approved.autonomous_control_issued is False
