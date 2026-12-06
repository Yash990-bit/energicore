"""Trailing moving-average baseline forecaster."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energicore.forecasting.base import BaseForecaster


class MovingAverageForecaster(BaseForecaster):
    """Predicts future demand using the trailing W-hour mean up to forecast origin t."""

    def __init__(self, window: int = 24, target_unit: str = "kWh") -> None:
        super().__init__(target_unit=target_unit)
        if window < 1:
            raise ValueError("Moving average window must be >= 1.")
        self.window = window
        self.model_name = f"moving_average_{window}h"
        self.model_version = "1.0.0"

    def predict_horizon(
        self,
        history_df: pd.DataFrame,
        origin_timestamp: pd.Timestamp,
        horizon: int = 24,
        timestamp_column: str = "timestamp",
        target_column: str = "total_consumption",
    ) -> pd.DataFrame:
        origin_ts = pd.Timestamp(origin_timestamp)
        hist = history_df[pd.to_datetime(history_df[timestamp_column]) <= origin_ts].sort_values(
            timestamp_column
        )
        if len(hist) < self.window:
            raise ValueError(
                f"Insufficient history ({len(hist)} rows) for {self.window}h moving average at {origin_ts}."
            )
        mean_val = float(hist[target_column].iloc[-self.window :].mean())
        preds = np.full(horizon, mean_val, dtype=np.float64)
        return self._build_forecast_frame(origin_ts, preds, horizon)
