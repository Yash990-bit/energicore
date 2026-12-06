"""Tests for weather forecast vintage leakage prevention."""

from __future__ import annotations

import pandas as pd
import pytest

from energicore.weather.weather_validation import validate_forecast_vintage_availability


def test_vintage_availability_allows_past_and_rejects_future() -> None:
    origin = pd.Timestamp("2024-01-01 12:00:00")
    valid_avail = pd.Series(pd.to_datetime(["2024-01-01 06:00:00", "2024-01-01 12:00:00"]))
    validate_forecast_vintage_availability(valid_avail, origin)

    future_avail = pd.Series(pd.to_datetime(["2024-01-01 12:00:00", "2024-01-01 18:00:00"]))
    with pytest.raises(ValueError, match="Weather vintage leakage detected"):
        validate_forecast_vintage_availability(future_avail, origin)
