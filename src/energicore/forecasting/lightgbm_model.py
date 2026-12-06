"""Direct multi-horizon LightGBM forecasting model (one regressor per horizon 1..24)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from energicore.features.calendar_features import build_calendar_features
from energicore.features.feature_pipeline import (
    FeatureConfig,
    build_horizon_dataset,
    build_origin_features,
)
from energicore.forecasting.base import BaseForecaster
from energicore.utils.logging_config import get_logger

logger = get_logger("forecasting.lightgbm")


class DirectLightGBMForecaster(BaseForecaster):
    """Direct 24-horizon LightGBM forecaster with strict target-timestamp split isolation."""

    model_name = "lightgbm_direct"
    model_version = f"lgb-{lgb.__version__}"

    def __init__(
        self,
        horizon: int = 24,
        feature_config: FeatureConfig | None = None,
        lgb_params: dict[str, Any] | None = None,
        early_stopping_rounds: int = 50,
        random_seed: int = 42,
        target_unit: str = "kWh",
    ) -> None:
        super().__init__(target_unit=target_unit)
        self.horizon = horizon
        self.feature_config = feature_config or FeatureConfig()
        self.early_stopping_rounds = early_stopping_rounds
        self.random_seed = random_seed
        self.lgb_params: dict[str, Any] = {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_samples": 20,
            "n_jobs": 4,
            "random_state": random_seed,
            "verbosity": -1,
        }
        if lgb_params:
            self.lgb_params.update(lgb_params)
            self.lgb_params["random_state"] = random_seed
            self.lgb_params["verbosity"] = -1

        self.models: dict[int, lgb.LGBMRegressor] = {}
        self.feature_names: list[str] = []
        self.training_duration_seconds: float = 0.0
        self.best_iterations: dict[int, int] = {}

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None = None,
        timestamp_column: str = "timestamp",
        target_column: str = "total_consumption",
        train_end: str | pd.Timestamp | None = None,
        val_start: str | pd.Timestamp | None = None,
        val_end: str | pd.Timestamp | None = None,
    ) -> "DirectLightGBMForecaster":
        """Train 24 horizon-specific LightGBM models using strictly isolated split targets."""
        t0 = time.perf_counter()
        self.models.clear()
        self.best_iterations.clear()

        if val_df is not None:
            combined_df = pd.concat([train_df, val_df], ignore_index=True).drop_duplicates(
                subset=[timestamp_column]
            ).sort_values(timestamp_column).reset_index(drop=True)
        else:
            combined_df = train_df.sort_values(timestamp_column).reset_index(drop=True)

        tr_end_ts = pd.Timestamp(train_end) if train_end is not None else pd.to_datetime(train_df[timestamp_column]).max()
        va_start_ts = pd.Timestamp(val_start) if val_start is not None else (
            pd.to_datetime(val_df[timestamp_column]).min() if val_df is not None else None
        )
        va_end_ts = pd.Timestamp(val_end) if val_end is not None else (
            pd.to_datetime(val_df[timestamp_column]).max() if val_df is not None else None
        )

        for h in range(1, self.horizon + 1):
            X_all, y_all, meta = build_horizon_dataset(
                combined_df,
                horizon=h,
                timestamp_column=timestamp_column,
                target_column=target_column,
                config=self.feature_config,
            )
            if not self.feature_names:
                self.feature_names = list(X_all.columns)

            # Strict target-timestamp filtering prevents future label leakage across splits
            train_mask = meta["target_timestamp"] <= tr_end_ts
            X_tr, y_tr = X_all.loc[train_mask], y_all.loc[train_mask]
            if X_tr.empty:
                raise ValueError(f"No training samples for horizon={h} with target <= {tr_end_ts}.")

            reg = lgb.LGBMRegressor(**self.lgb_params)
            if val_df is not None and va_start_ts is not None and va_end_ts is not None:
                val_mask = (meta["target_timestamp"] >= va_start_ts) & (meta["target_timestamp"] <= va_end_ts)
                X_va, y_va = X_all.loc[val_mask], y_all.loc[val_mask]
                if not X_va.empty:
                    reg.fit(
                        X_tr,
                        y_tr,
                        eval_set=[(X_va, y_va)],
                        callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
                    )
                    self.best_iterations[h] = int(getattr(reg, "best_iteration_", self.lgb_params["n_estimators"]) or self.lgb_params["n_estimators"])
                else:
                    reg.fit(X_tr, y_tr)
            else:
                reg.fit(X_tr, y_tr)

            self.models[h] = reg

        self.training_duration_seconds = round(time.perf_counter() - t0, 4)
        logger.info(
            "Trained DirectLightGBMForecaster (%d horizons, %d features) in %.2fs.",
            self.horizon,
            len(self.feature_names),
            self.training_duration_seconds,
        )
        return self

    def predict_horizon(
        self,
        history_df: pd.DataFrame,
        origin_timestamp: pd.Timestamp,
        horizon: int = 24,
        timestamp_column: str = "timestamp",
        target_column: str = "total_consumption",
    ) -> pd.DataFrame:
        if not self.models:
            raise RuntimeError("DirectLightGBMForecaster must be fitted before calling predict_horizon.")
        if horizon > self.horizon:
            raise ValueError(f"Requested horizon {horizon} exceeds trained max horizon {self.horizon}.")

        origin_ts = pd.Timestamp(origin_timestamp)
        max_lookback = max(max(self.feature_config.lags), max(self.feature_config.rolling_windows)) + 5
        hist = history_df[pd.to_datetime(history_df[timestamp_column]) <= origin_ts].sort_values(
            timestamp_column
        )
        if len(hist) > max_lookback:
            hist = hist.iloc[-max_lookback:].copy()

        origin_feats = build_origin_features(
            hist,
            timestamp_column=timestamp_column,
            target_column=target_column,
            config=self.feature_config,
        )
        if origin_ts not in origin_feats.index:
            raise KeyError(f"Origin timestamp {origin_ts} not found in history.")

        row_origin = origin_feats.loc[[origin_ts]]
        if row_origin.isna().any().any():
            raise ValueError(f"Insufficient history at {origin_ts} to compute all lag/rolling features.")

        preds: list[float] = []
        for h in range(1, horizon + 1):
            target_ts = pd.DatetimeIndex([origin_ts + pd.Timedelta(hours=h)])
            cal_df = build_calendar_features(
                target_ts,
                prefix="target_",
                include_cyclical=self.feature_config.include_cyclical,
                include_annual_cyclical=self.feature_config.include_annual_cyclical,
            )
            cal_df.index = row_origin.index
            X_row = pd.concat([row_origin, cal_df], axis=1)[self.feature_names]
            pred_val = float(self.models[h].predict(X_row)[0])
            preds.append(pred_val)

        return self._build_forecast_frame(origin_ts, preds, horizon)

    def save(self, model_dir: Path) -> Path:
        """Persist trained horizon models and schema metadata."""
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.models, model_dir / "lightgbm_models.joblib")
        meta = {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "horizon": self.horizon,
            "target_unit": self.target_unit,
            "random_seed": self.random_seed,
            "lgb_params": self.lgb_params,
            "feature_names": self.feature_names,
            "best_iterations": self.best_iterations,
            "training_duration_seconds": self.training_duration_seconds,
        }
        (model_dir / "lightgbm_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return model_dir

    @classmethod
    def load(cls, model_dir: Path, feature_config: FeatureConfig | None = None) -> "DirectLightGBMForecaster":
        """Load a persisted DirectLightGBMForecaster from disk."""
        meta = json.loads((model_dir / "lightgbm_metadata.json").read_text(encoding="utf-8"))
        inst = cls(
            horizon=meta["horizon"],
            feature_config=feature_config,
            lgb_params=meta["lgb_params"],
            random_seed=meta["random_seed"],
            target_unit=meta["target_unit"],
        )
        inst.models = joblib.load(model_dir / "lightgbm_models.joblib")
        inst.feature_names = meta["feature_names"]
        inst.best_iterations = {int(k): int(v) for k, v in meta.get("best_iterations", {}).items()}
        inst.training_duration_seconds = float(meta.get("training_duration_seconds", 0.0))
        return inst
