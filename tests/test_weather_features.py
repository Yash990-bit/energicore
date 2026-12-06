"""Tests for weather features, CDH/HDH degree hours, and climatology anomaly."""

from __future__ import annotations

import pandas as pd
import pytest

from energicore.features.energy_weather_features import (
    build_energy_weather_features,
    fit_temperature_climatology,
)
from energicore.features.weather_features import build_weather_features


def test_weather_and_energy_features() -> None:
    ts = pd.date_range("2014-07-01 00:00:00", periods=24, freq="1h")
    w = pd.DataFrame(
        {
            "timestamp": ts,
            "temperature_2m": [15.0] * 12 + [26.0] * 12,
            "relative_humidity_2m": [60.0] * 24,
            "apparent_temperature": [15.0] * 12 + [27.0] * 12,
            "dew_point_2m": [10.0] * 24,
            "precipitation": [0.0] * 20 + [2.5] * 4,
            "cloud_cover": [20.0] * 24,
            "wind_speed_10m": [5.0] * 24,
            "shortwave_radiation": [300.0] * 24,
        }
    )

    wf = build_weather_features(w)
    assert wf["wx_temp_diff_1h"].iloc[12] == pytest.approx(11.0)
    assert wf["wx_is_rain"].iloc[20] == 1
    assert wf["wx_precip_roll_sum_24h"].iloc[23] == pytest.approx(10.0)

    clim = fit_temperature_climatology(w.iloc[:12])
    ewf = build_energy_weather_features(
        w, cooling_base_c=22.0, heating_base_c=18.0, climatology_df=clim
    )
    # First 12 hours at 15C -> HDH = 3.0, CDH = 0.0
    assert ewf["ewx_hdh"].iloc[0] == pytest.approx(3.0)
    assert ewf["ewx_cdh"].iloc[0] == pytest.approx(0.0)
    # Last 12 hours at 26C -> CDH = 4.0, HDH = 0.0
    assert ewf["ewx_cdh"].iloc[12] == pytest.approx(4.0)
    assert ewf["ewx_cdh_sum_6h"].iloc[17] == pytest.approx(24.0)
