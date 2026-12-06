"""Base forecaster interface and forecast output validation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd

FORECAST_COLUMNS = [
    "forecast_origin",
    "target_timestamp",
    "horizon",
    "predicted_demand",
    "model_name",
    "model_version",
    "target_unit",
]


def validate_forecast_df(df: pd.DataFrame, expected_horizon: int = 24) -> None:
    """Validate structured 24-hour forecast DataFrame invariants."""
    missing_cols = [c for c in FORECAST_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Forecast output missing columns: {missing_cols}")
    if len(df) != expected_horizon:
        raise ValueError(f"Expected {expected_horizon} forecast rows, got {len(df)}.")
    expected_horizons = list(range(1, expected_horizon + 1))
    if df["horizon"].tolist() != expected_horizons:
        raise ValueError(f"Horizons must be 1..{expected_horizon}, got {df['horizon'].tolist()}")
    if df["target_timestamp"].duplicated().any():
        raise ValueError("Duplicate target_timestamp values in forecast output.")
    if not df["target_timestamp"].is_monotonic_increasing:
        raise ValueError("Forecast target_timestamp must be strictly increasing.")
    preds = df["predicted_demand"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(preds)):
        raise ValueError("Forecast contains non-finite (NaN/Inf) predictions.")


class BaseForecaster(ABC):
    """Abstract base class for all EnergiCore forecasting models."""

    model_name: str = "base"
    model_version: str = "1.0.0"

    def __init__(self, target_unit: str = "kWh") -> None:
        self.target_unit = target_unit

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None, **kwargs: Any) -> "BaseForecaster":
        """Fit the model on training data (no-op for parameter-free baselines)."""
        return self

    @abstractmethod
    def predict_horizon(
        self,
        history_df: pd.DataFrame,
        origin_timestamp: pd.Timestamp,
        horizon: int = 24,
        timestamp_column: str = "timestamp",
        target_column: str = "total_consumption",
    ) -> pd.DataFrame:
        """Generate a validated multi-horizon forecast from `origin_timestamp`."""

    def _build_forecast_frame(
        self,
        origin_timestamp: pd.Timestamp,
        predictions: list[float] | np.ndarray,
        horizon: int,
    ) -> pd.DataFrame:
        target_ts = [origin_timestamp + pd.Timedelta(hours=h) for h in range(1, horizon + 1)]
        df = pd.DataFrame(
            {
                "forecast_origin": pd.Timestamp(origin_timestamp),
                "target_timestamp": pd.to_datetime(target_ts),
                "horizon": list(range(1, horizon + 1)),
                "predicted_demand": np.asarray(predictions, dtype=np.float64),
                "model_name": self.model_name,
                "model_version": self.model_version,
                "target_unit": self.target_unit,
            }
        )
        validate_forecast_df(df, expected_horizon=horizon)
        return df
