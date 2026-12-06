"""Naive persistence forecaster (predicts latest observed value at origin)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energicore.forecasting.base import BaseForecaster


class NaiveForecaster(BaseForecaster):
    """Predicts future demand for all horizons using the value at forecast origin t."""

    model_name = "naive"
    model_version = "1.0.0"

    def predict_horizon(
        self,
        history_df: pd.DataFrame,
        origin_timestamp: pd.Timestamp,
        horizon: int = 24,
        timestamp_column: str = "timestamp",
        target_column: str = "total_consumption",
    ) -> pd.DataFrame:
        origin_ts = pd.Timestamp(origin_timestamp)
        ts_series = pd.to_datetime(history_df[timestamp_column])
        match = history_df.loc[ts_series == origin_ts, target_column]
        if match.empty:
            raise KeyError(f"Origin timestamp {origin_ts} not found in history.")
        val = float(match.iloc[-1])
        preds = np.full(horizon, val, dtype=np.float64)
        return self._build_forecast_frame(origin_ts, preds, horizon)
