"""Tests for rolling-origin backtesting and split isolation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energicore.evaluation.backtesting import run_rolling_backtest
from energicore.forecasting.seasonal_naive import SeasonalNaiveForecaster


def test_rolling_backtest_respects_split_bounds() -> None:
    ts = pd.date_range("2014-01-01 00:00:00", periods=300, freq="1h")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "total_consumption": 100.0 + 20.0 * np.sin(2 * np.pi * np.arange(300) / 24.0),
        }
    )
    split_start = pd.Timestamp("2014-01-09 00:00:00")
    split_end = pd.Timestamp("2014-01-12 23:00:00")

    res = run_rolling_backtest(
        model=SeasonalNaiveForecaster(season_length=24),
        full_df=df,
        split_name="validation",
        split_start=split_start,
        split_end=split_end,
        horizon=24,
        stride_hours=24,
        min_history_hours=168,
    )
    assert res.valid_origins >= 3
    assert res.forecasts_df["target_timestamp"].min() >= split_start
    assert res.forecasts_df["target_timestamp"].max() <= split_end
    assert len(res.horizon_metrics) == 24
