"""Weather-aware direct 24-horizon LightGBM forecaster with strict Track B/C/D separation."""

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
from energicore.features.energy_weather_features import (
    build_energy_weather_features,
    fit_temperature_climatology,
)
from energicore.features.feature_pipeline import (
    FeatureConfig,
    build_horizon_dataset,
    build_origin_features,
)
from energicore.features.weather_features import build_weather_features
from energicore.utils.logging_config import get_logger
from energicore.weather.weather_validation import validate_forecast_vintage_availability

logger = get_logger("forecasting.weather_lightgbm")

VALID_EXPERIMENT_TYPES = {"oracle", "forecast_vintage", "live_forecast"}


class WeatherAwareLightGBMForecaster:
    """Direct 24-horizon LightGBM combining demand history with aligned weather features."""

    model_name = "lightgbm_weather_aware"
    model_version = f"lgb-{lgb.__version__}"

    def __init__(
        self,
        experiment_type: str = "oracle",
        horizon: int = 24,
        feature_config: FeatureConfig | None = None,
        cooling_base_c: float = 22.0,
        heating_base_c: float = 18.0,
        lgb_params: dict[str, Any] | None = None,
        early_stopping_rounds: int = 50,
        random_seed: int = 42,
        target_unit: str = "kWh",
        weather_feature_prefixes: tuple[str, ...] = ("wx_", "ewx_"),
    ) -> None:
        if experiment_type not in VALID_EXPERIMENT_TYPES:
            raise ValueError(
                f"Invalid experiment_type={experiment_type!r}; expected one of {sorted(VALID_EXPERIMENT_TYPES)}."
            )
        self.experiment_type = experiment_type
        self.model_name = f"lightgbm_weather_{experiment_type}"
        self.horizon = horizon
        self.feature_config = feature_config or FeatureConfig()
        self.cooling_base_c = cooling_base_c
        self.heating_base_c = heating_base_c
        self.early_stopping_rounds = early_stopping_rounds
        self.random_seed = random_seed
        self.target_unit = target_unit
        self.weather_feature_prefixes = weather_feature_prefixes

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
        self.climatology_df: pd.DataFrame | None = None
        self.training_duration_seconds: float = 0.0
        self.best_iterations: dict[int, int] = {}

    def _build_weather_feature_table(
        self,
        weather_df: pd.DataFrame,
        timestamp_column: str = "timestamp",
    ) -> pd.DataFrame:
        wx = build_weather_features(weather_df, timestamp_column=timestamp_column, prefix="wx_")
        ewx = build_energy_weather_features(
            weather_df,
            cooling_base_c=self.cooling_base_c,
            heating_base_c=self.heating_base_c,
            climatology_df=self.climatology_df,
            timestamp_column=timestamp_column,
            prefix="ewx_",
        )
        merged = wx.merge(ewx, on=timestamp_column, how="inner")
        keep_cols = [timestamp_column] + [
            c for c in merged.columns if c.startswith(self.weather_feature_prefixes)
        ]
        return merged[keep_cols].set_index(timestamp_column)

    def fit(
        self,
        demand_df: pd.DataFrame,
        weather_df: pd.DataFrame,
        train_end: str | pd.Timestamp,
        val_start: str | pd.Timestamp | None = None,
        val_end: str | pd.Timestamp | None = None,
        timestamp_column: str = "timestamp",
        target_column: str = "total_consumption",
    ) -> "WeatherAwareLightGBMForecaster":
        """Train 24 horizon models on merged demand + weather features."""
        t0 = time.perf_counter()
        self.models.clear()
        self.best_iterations.clear()

        tr_end_ts = pd.Timestamp(train_end)
        va_start_ts = pd.Timestamp(val_start) if val_start is not None else None
        va_end_ts = pd.Timestamp(val_end) if val_end is not None else None

        # Fit temperature climatology strictly on training weather (never validation/test)
        w_ts = pd.to_datetime(weather_df[timestamp_column])
        train_weather = weather_df[w_ts <= tr_end_ts]
        if "temperature_2m" in weather_df.columns and not train_weather.empty:
            self.climatology_df = fit_temperature_climatology(
                train_weather, timestamp_column=timestamp_column, temp_column="temperature_2m"
            )

        wx_table = self._build_weather_feature_table(weather_df, timestamp_column=timestamp_column)

        for h in range(1, self.horizon + 1):
            X_dem, y_all, meta = build_horizon_dataset(
                demand_df,
                horizon=h,
                timestamp_column=timestamp_column,
                target_column=target_column,
                config=self.feature_config,
            )
            wx_aligned = wx_table.reindex(meta["target_timestamp"]).reset_index(drop=True)
            X_full = pd.concat([X_dem, wx_aligned], axis=1)
            valid_mask = ~X_full.isna().any(axis=1)
            X_full = X_full.loc[valid_mask].reset_index(drop=True)
            y_valid = y_all.loc[valid_mask].reset_index(drop=True)
            meta_valid = meta.loc[valid_mask].reset_index(drop=True)

            if not self.feature_names:
                self.feature_names = list(X_full.columns)

            train_mask = meta_valid["target_timestamp"] <= tr_end_ts
            X_tr, y_tr = X_full.loc[train_mask], y_valid.loc[train_mask]
            if X_tr.empty:
                raise ValueError(f"No weather-aligned training rows for horizon={h}.")

            reg = lgb.LGBMRegressor(**self.lgb_params)
            if va_start_ts is not None and va_end_ts is not None:
                val_mask = (meta_valid["target_timestamp"] >= va_start_ts) & (
                    meta_valid["target_timestamp"] <= va_end_ts
                )
                X_va, y_va = X_full.loc[val_mask], y_valid.loc[val_mask]
                if not X_va.empty:
                    reg.fit(
                        X_tr,
                        y_tr,
                        eval_set=[(X_va, y_va)],
                        callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
                    )
                    self.best_iterations[h] = int(
                        getattr(reg, "best_iteration_", self.lgb_params["n_estimators"])
                        or self.lgb_params["n_estimators"]
                    )
                else:
                    reg.fit(X_tr, y_tr)
            else:
                reg.fit(X_tr, y_tr)

            self.models[h] = reg

        self.training_duration_seconds = round(time.perf_counter() - t0, 4)
        logger.info(
            "Trained %s (%d horizons, %d features) in %.2fs.",
            self.model_name,
            self.horizon,
            len(self.feature_names),
            self.training_duration_seconds,
        )
        return self

    def predict_horizon(
        self,
        demand_history_df: pd.DataFrame,
        weather_context_df: pd.DataFrame,
        origin_timestamp: pd.Timestamp,
        horizon: int = 24,
        timestamp_column: str = "timestamp",
        target_column: str = "total_consumption",
    ) -> pd.DataFrame:
        """Predict next `horizon` hours from `origin_timestamp` using demand history + aligned weather."""
        if not self.models:
            raise RuntimeError("Model must be fitted before calling predict_horizon.")

        origin_ts = pd.Timestamp(origin_timestamp)

        # Operational tracks must enforce weather vintage availability <= origin
        if self.experiment_type != "oracle":
            if "data_product_type" in weather_context_df.columns:
                products = set(weather_context_df["data_product_type"].unique())
                if "historical_reanalysis" in products:
                    raise ValueError(
                        "Leakage guard: historical_reanalysis cannot be used in operational mode."
                    )
            if "forecast_initialization_timestamp" in weather_context_df.columns:
                init_col = weather_context_df["forecast_initialization_timestamp"].dropna()
                if init_col.empty:
                    raise ValueError(
                        "Operational weather forecast missing forecast_initialization_timestamp."
                    )
                validate_forecast_vintage_availability(init_col, origin_ts)

        max_lookback = max(max(self.feature_config.lags), max(self.feature_config.rolling_windows)) + 5
        hist = demand_history_df[
            pd.to_datetime(demand_history_df[timestamp_column]) <= origin_ts
        ].sort_values(timestamp_column)
        if len(hist) > max_lookback:
            hist = hist.iloc[-max_lookback:].copy()

        origin_feats = build_origin_features(
            hist, timestamp_column=timestamp_column, target_column=target_column, config=self.feature_config
        )
        row_origin = origin_feats.loc[[origin_ts]]
        wx_table = self._build_weather_feature_table(weather_context_df, timestamp_column=timestamp_column)

        preds: list[float] = []
        target_timestamps: list[pd.Timestamp] = []
        for h in range(1, horizon + 1):
            t_ts = origin_ts + pd.Timedelta(hours=h)
            target_timestamps.append(t_ts)
            if t_ts not in wx_table.index:
                raise KeyError(f"Missing weather features for target timestamp {t_ts}.")
            cal_df = build_calendar_features(
                pd.DatetimeIndex([t_ts]),
                prefix="target_",
                include_cyclical=self.feature_config.include_cyclical,
                include_annual_cyclical=self.feature_config.include_annual_cyclical,
            )
            cal_df.index = row_origin.index
            wx_row = wx_table.loc[[t_ts]].reset_index(drop=True)
            wx_row.index = row_origin.index
            X_row = pd.concat([row_origin, cal_df, wx_row], axis=1)[self.feature_names]
            if X_row.isna().any().any():
                raise ValueError(f"Incomplete weather/demand features at target {t_ts}.")
            preds.append(float(self.models[h].predict(X_row)[0]))

        return pd.DataFrame(
            {
                "forecast_origin": origin_ts,
                "target_timestamp": pd.to_datetime(target_timestamps),
                "horizon": list(range(1, horizon + 1)),
                "predicted_demand": np.asarray(preds, dtype=np.float64),
                "model_name": self.model_name,
                "model_version": self.model_version,
                "target_unit": self.target_unit,
                "experiment_type": self.experiment_type,
            }
        )

    def save(self, model_dir: Path) -> Path:
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.models, model_dir / "weather_lightgbm_models.joblib")
        if self.climatology_df is not None:
            self.climatology_df.to_parquet(model_dir / "climatology.parquet", index=False)
        meta = {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "experiment_type": self.experiment_type,
            "horizon": self.horizon,
            "cooling_base_c": self.cooling_base_c,
            "heating_base_c": self.heating_base_c,
            "feature_names": self.feature_names,
            "lgb_params": self.lgb_params,
            "random_seed": self.random_seed,
            "target_unit": self.target_unit,
            "training_duration_seconds": self.training_duration_seconds,
        }
        (model_dir / "weather_lightgbm_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return model_dir

    @classmethod
    def load(cls, model_dir: Path, feature_config: FeatureConfig | None = None) -> "WeatherAwareLightGBMForecaster":
        meta = json.loads((model_dir / "weather_lightgbm_metadata.json").read_text(encoding="utf-8"))
        inst = cls(
            experiment_type=meta["experiment_type"],
            horizon=meta["horizon"],
            feature_config=feature_config,
            cooling_base_c=meta["cooling_base_c"],
            heating_base_c=meta["heating_base_c"],
            lgb_params=meta["lgb_params"],
            random_seed=meta["random_seed"],
            target_unit=meta["target_unit"],
        )
        inst.models = joblib.load(model_dir / "weather_lightgbm_models.joblib")
        inst.feature_names = meta["feature_names"]
        clim_path = model_dir / "climatology.parquet"
        if clim_path.exists():
            inst.climatology_df = pd.read_parquet(clim_path)
        return inst
