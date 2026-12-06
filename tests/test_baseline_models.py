"""Tests for naive, seasonal naive, and moving-average baseline forecasters."""

from __future__ import annotations

import pandas as pd
import pytest

from energicore.forecasting.moving_average import MovingAverageForecaster
from energicore.forecasting.naive import NaiveForecaster
from energicore.forecasting.seasonal_naive import SeasonalNaiveForecaster


def _make_history(hours: int = 200) -> pd.DataFrame:
    ts = pd.date_range("2014-01-01 00:00:00", periods=hours, freq="1h")
    return pd.DataFrame({"timestamp": ts, "total_consumption": [float(i) for i in range(hours)]})


def test_naive_forecaster() -> None:
    df = _make_history(50)
    origin = pd.Timestamp("2014-01-02 00:00:00")  # index 24 -> value 24.0
    fc = NaiveForecaster().predict_horizon(df, origin, horizon=24)
    assert len(fc) == 24
    assert (fc["predicted_demand"] == 24.0).all()
    assert fc["target_timestamp"].iloc[0] == origin + pd.Timedelta(hours=1)
    assert fc["target_timestamp"].iloc[-1] == origin + pd.Timedelta(hours=24)


def test_seasonal_naive_daily_and_weekly() -> None:
    df = _make_history(200)
    origin = pd.Timestamp("2014-01-08 00:00:00")  # index 168
    fc_24 = SeasonalNaiveForecaster(season_length=24).predict_horizon(df, origin, horizon=24)
    # h=1 -> origin + 1 - 24 = index 145 -> value 145.0
    assert fc_24["predicted_demand"].iloc[0] == pytest.approx(145.0)
    assert fc_24["predicted_demand"].iloc[-1] == pytest.approx(168.0)

    fc_168 = SeasonalNaiveForecaster(season_length=168).predict_horizon(df, origin, horizon=24)
    assert fc_168["predicted_demand"].iloc[0] == pytest.approx(1.0)
    assert fc_168["predicted_demand"].iloc[-1] == pytest.approx(24.0)


def test_moving_average_forecaster() -> None:
    df = _make_history(50)
    origin = pd.Timestamp("2014-01-02 00:00:00")  # index 24 -> last 6 values: 19..24 -> mean 21.5
    fc = MovingAverageForecaster(window=6).predict_horizon(df, origin, horizon=24)
    assert fc["predicted_demand"].to_numpy() == pytest.approx(21.5)
