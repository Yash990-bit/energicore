"""Tests for TimesFM adapter (mocked) and prediction interface."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from energicore.forecasting.prediction import generate_forecast
from energicore.forecasting.timesfm_model import TimesFMForecaster


def test_timesfm_adapter_with_mock_backend() -> None:
    mock_backend = MagicMock()
    mock_backend.forecast.return_value = (np.full((1, 24), 123.45), None)

    ts = pd.date_range("2014-01-01 00:00:00", periods=60, freq="1h")
    df = pd.DataFrame({"timestamp": ts, "total_consumption": np.linspace(100, 150, 60)})
    origin = pd.Timestamp(ts[-1])

    tfm = TimesFMForecaster(context_length=48, max_horizon=24, _backend_model=mock_backend)
    fc = generate_forecast(df, origin_timestamp=origin, horizon=24, model=tfm)
    assert len(fc) == 24
    assert np.allclose(fc["predicted_demand"], 123.45)
    assert fc["model_name"].iloc[0] == "timesfm_2p5_200m"
