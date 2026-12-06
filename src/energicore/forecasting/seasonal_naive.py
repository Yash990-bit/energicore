"""Daily (24h) and weekly (168h) seasonal naive baseline forecasters."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energicore.forecasting.base import BaseForecaster


class SeasonalNaiveForecaster(BaseForecaster):
    """Predicts `origin + h` using `origin + h - season_length` (strictly <= origin)."""

    def __init__(self, season_length: int = 24, target_unit: str = "kWh") -> None:
        super().__init__(target_unit=target_unit)
        if season_length < 1:
            raise ValueError("season_length must be >= 1.")
        self.season_length = season_length
        self.model_name = f"seasonal_naive_{season_length}h"
        self.model_version = "1.0.0"

    def predict_horizon(
        self,
        history_df: pd.DataFrame,
        origin_timestamp: pd.Timestamp,
        horizon: int = 24,
        timestamp_column: str = "timestamp",
        target_column: str = "total_consumption",
    ) -> pd.DataFrame:
        if horizon > self.season_length:
            raise ValueError(
                f"Horizon ({horizon}) exceeds season_length ({self.season_length}); "
                "would require future observations."
            )
        origin_ts = pd.Timestamp(origin_timestamp)
        hist = history_df[pd.to_datetime(history_df[timestamp_column]) <= origin_ts].copy()
        hist[timestamp_column] = pd.to_datetime(hist[timestamp_column])
        lookup = hist.set_index(timestamp_column)[target_column]

        preds: list[float] = []
        for h in range(1, horizon + 1):
            ref_ts = origin_ts + pd.Timedelta(hours=h - self.season_length)
            if ref_ts > origin_ts:
                raise RuntimeError(f"Leakage guard triggered: ref_ts {ref_ts} > origin {origin_ts}")
            if ref_ts not in lookup.index:
                raise KeyError(f"Missing seasonal reference timestamp {ref_ts} for origin {origin_ts}.")
            val = float(lookup.loc[ref_ts])
            if not np.isfinite(val):
                raise ValueError(f"Non-finite seasonal reference value at {ref_ts}.")
            preds.append(val)

        return self._build_forecast_frame(origin_ts, preds, horizon)
