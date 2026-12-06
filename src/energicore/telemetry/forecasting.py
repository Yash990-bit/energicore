"""Phase 9.5 Workload-aware LightGBM forecaster and facility model comparison."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from energicore.evaluation.backtesting import run_rolling_backtest
from energicore.evaluation.external_validation import build_chronological_splits
from energicore.features.calendar_features import build_calendar_features
from energicore.forecasting.base import BaseForecaster
from energicore.forecasting.lightgbm_model import DirectLightGBMForecaster
from energicore.forecasting.naive import NaiveForecaster
from energicore.forecasting.seasonal_naive import SeasonalNaiveForecaster
from energicore.telemetry.features import (
    build_telemetry_horizon_dataset,
    build_telemetry_origin_features,
)


class WorkloadAwareLightGBMForecaster(BaseForecaster):
    """Direct multi-horizon LightGBM using historical IT/cooling/weather + power features."""

    model_name = "workload_aware_lightgbm"
    model_version = f"lgb-{lgb.__version__}"

    def __init__(
        self,
        horizon: int = 24,
        random_seed: int = 42,
        target_unit: str = "kW",
    ) -> None:
        super().__init__(target_unit=target_unit)
        self.horizon = horizon
        self.random_seed = random_seed
        self.models: dict[int, lgb.LGBMRegressor] = {}
        self.feature_names: list[str] = []

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None = None,
        timestamp_column: str = "timestamp",
        target_column: str = "facility_power_kw",
    ) -> "WorkloadAwareLightGBMForecaster":
        self.models.clear()
        combined = (
            pd.concat([train_df, val_df], ignore_index=True)
            .drop_duplicates(subset=[timestamp_column])
            .sort_values(timestamp_column)
            .reset_index(drop=True)
            if val_df is not None
            else train_df.sort_values(timestamp_column).reset_index(drop=True)
        )
        tr_end = pd.to_datetime(train_df[timestamp_column]).max()
        va_start = pd.to_datetime(val_df[timestamp_column]).min() if val_df is not None else None
        va_end = pd.to_datetime(val_df[timestamp_column]).max() if val_df is not None else None

        for h in range(1, self.horizon + 1):
            X_all, y_all, t_ts = build_telemetry_horizon_dataset(
                combined, horizon=h, timestamp_col=timestamp_column, target_col=target_column
            )
            if h == 1:
                self.feature_names = list(X_all.columns)

            tr_mask = t_ts <= tr_end
            X_tr, y_tr = X_all.loc[tr_mask], y_all.loc[tr_mask]
            if X_tr.empty:
                raise ValueError(f"Insufficient training telemetry rows for horizon h={h}.")

            reg = lgb.LGBMRegressor(
                n_estimators=200,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=10,
                n_jobs=2,
                random_state=self.random_seed,
                verbosity=-1,
            )
            if va_start is not None and va_end is not None:
                va_mask = (t_ts >= va_start) & (t_ts <= va_end)
                X_va, y_va = X_all.loc[va_mask], y_all.loc[va_mask]
                if not X_va.empty:
                    reg.fit(
                        X_tr,
                        y_tr,
                        eval_set=[(X_va, y_va)],
                        callbacks=[lgb.early_stopping(30, verbose=False)],
                    )
                else:
                    reg.fit(X_tr, y_tr)
            else:
                reg.fit(X_tr, y_tr)
            self.models[h] = reg
        return self

    def predict_horizon(
        self,
        history_df: pd.DataFrame,
        origin_timestamp: pd.Timestamp,
        horizon: int = 24,
        timestamp_column: str = "timestamp",
        target_column: str = "facility_power_kw",
    ) -> pd.DataFrame:
        if not self.models:
            raise RuntimeError("WorkloadAwareLightGBMForecaster must be fitted before prediction.")
        origin_ts = pd.Timestamp(origin_timestamp)
        hist = history_df[pd.to_datetime(history_df[timestamp_column]) <= origin_ts].copy()
        feats_all = build_telemetry_origin_features(hist, timestamp_col=timestamp_column, target_col=target_column)
        if origin_ts not in feats_all.index:
            raise ValueError(f"Origin {origin_ts} not found in telemetry history.")
        origin_row = feats_all.loc[[origin_ts]]
        if origin_row.isna().any(axis=None):
            raise ValueError(f"Missing required telemetry/lag features at origin {origin_ts}.")

        preds: list[float] = []
        for h in range(1, horizon + 1):
            t_ts = pd.DatetimeIndex([origin_ts + pd.Timedelta(hours=h)])
            cal = build_calendar_features(t_ts, include_cyclical=True, include_annual_cyclical=False)
            cal.index = origin_row.index
            X_h = pd.concat([origin_row, cal], axis=1)[self.feature_names]
            preds.append(float(self.models[h].predict(X_h)[0]))
        return self._build_forecast_frame(origin_ts, np.asarray(preds, dtype=np.float64), horizon)


def _evaluate_model_on_test_origins(
    forecaster: Any,
    history_df: pd.DataFrame,
    actual_lookup: pd.Series,
    candidate_origins: pd.DatetimeIndex,
    horizon: int,
    target_unit: str = "kW",
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate a forecaster over candidate origins, excluding missing or non-finite actuals."""
    from energicore.evaluation.metrics import compute_all_metrics

    frames: list[pd.DataFrame] = []
    excluded_origins = 0
    for org in candidate_origins:
        try:
            fc = forecaster.predict_horizon(history_df, pd.Timestamp(org), horizon=horizon)
            targets = [pd.Timestamp(t) for t in fc["target_timestamp"]]
            if any(t not in actual_lookup.index for t in targets):
                excluded_origins += 1
                continue
            acts = np.asarray([float(actual_lookup.loc[t]) for t in targets], dtype=np.float64)
            if not np.all(np.isfinite(acts)):
                excluded_origins += 1
                continue
            preds = np.asarray(fc["predicted_demand"], dtype=np.float64)
            if not np.all(np.isfinite(preds)):
                excluded_origins += 1
                continue
            fc["actual_demand"] = acts
            frames.append(fc)
        except Exception:
            excluded_origins += 1

    if not frames:
        empty_fc = pd.DataFrame(
            columns=["forecast_origin", "target_timestamp", "horizon", "predicted_demand", "actual_demand"]
        )
        metrics: dict[str, Any] = {
            "status": "NOT EVALUATED",
            "reason": "No valid test origins with finite actuals remained.",
            "n_samples": 0,
            "valid_origins": 0,
            "excluded_origins": int(excluded_origins),
        }
        return metrics, empty_fc

    combined_fc = pd.concat(frames, ignore_index=True)
    metrics = compute_all_metrics(combined_fc["actual_demand"], combined_fc["predicted_demand"], unit=target_unit)
    metrics["status"] = "EVALUATED"
    metrics["valid_origins"] = int(len(frames))
    metrics["excluded_origins"] = int(excluded_origins)
    return metrics, combined_fc


def run_facility_benchmark(
    telemetry_df: pd.DataFrame,
    horizon: int = 24,
    stride_hours: int = 24,
) -> dict[str, Any]:
    """Run chronological Train -> Val -> Cal -> Test comparison on facility telemetry."""
    work = telemetry_df.sort_values("timestamp").reset_index(drop=True)
    splits = build_chronological_splits(
        work,
        timestamp_col="timestamp",
        train_ratio=0.60,
        validation_ratio=0.15,
        calibration_ratio=0.10,
        test_ratio=0.15,
        horizon_gap_hours=horizon,
    )
    train_df = work[work["timestamp"] <= pd.Timestamp(splits["train"]["end"])].copy()
    val_df = work[
        (work["timestamp"] >= pd.Timestamp(splits["validation"]["start"]))
        & (work["timestamp"] <= pd.Timestamp(splits["validation"]["end"]))
    ].copy()

    demand_only_df = work[["timestamp", "facility_power_kw"]].rename(columns={"facility_power_kw": "total_consumption"})
    demand_train = train_df[["timestamp", "facility_power_kw"]].rename(columns={"facility_power_kw": "total_consumption"})
    demand_val = val_df[["timestamp", "facility_power_kw"]].rename(columns={"facility_power_kw": "total_consumption"})

    test_start = pd.Timestamp(splits["test"]["start"])
    test_end = pd.Timestamp(splits["test"]["end"])
    candidate_origins = pd.date_range(
        start=test_start - pd.Timedelta(hours=1),
        end=test_end - pd.Timedelta(hours=horizon),
        freq=f"{stride_hours}h",
    )
    actual_lookup = work.set_index("timestamp")["facility_power_kw"]

    models_results: dict[str, Any] = {}
    forecasts_by_model: dict[str, pd.DataFrame] = {}

    for base_m in [NaiveForecaster(target_unit="kW"), SeasonalNaiveForecaster(season_length=24, target_unit="kW")]:
        metrics, fc_df = _evaluate_model_on_test_origins(
            base_m, demand_only_df, actual_lookup, candidate_origins, horizon=horizon, target_unit="kW"
        )
        models_results[base_m.model_name] = metrics
        forecasts_by_model[base_m.model_name] = fc_df

    lgb_base = DirectLightGBMForecaster(horizon=horizon, target_unit="kW")
    lgb_base.fit(demand_train, val_df=demand_val)
    lgb_metrics, lgb_fc = _evaluate_model_on_test_origins(
        lgb_base, demand_only_df, actual_lookup, candidate_origins, horizon=horizon, target_unit="kW"
    )
    models_results["lightgbm_direct"] = lgb_metrics
    forecasts_by_model["lightgbm_direct"] = lgb_fc

    wl_lgb = WorkloadAwareLightGBMForecaster(horizon=horizon, target_unit="kW")
    wl_lgb.fit(train_df, val_df=val_df)
    wl_metrics, wl_fc = _evaluate_model_on_test_origins(
        wl_lgb, work, actual_lookup, candidate_origins, horizon=horizon, target_unit="kW"
    )
    models_results["workload_aware_lightgbm"] = wl_metrics
    forecasts_by_model["workload_aware_lightgbm"] = wl_fc

    return {
        "splits": splits,
        "models": models_results,
        "forecasts_by_model": forecasts_by_model,
    }
