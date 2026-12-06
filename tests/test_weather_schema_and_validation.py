"""Tests for Open-Meteo response parsing, DST/UTC alignment, and weather validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from energicore.quality.checks import CheckStatus
from energicore.weather.base import WeatherFetchResult, WeatherQuery
from energicore.weather.response_parser import parse_open_meteo_response
from energicore.weather.weather_schema import WeatherDataProduct, WeatherLocation
from energicore.weather.weather_validation import validate_weather_df


def test_parse_and_validate_with_timezone_and_dst(tmp_path: Path) -> None:
    loc = WeatherLocation("pt_test", 38.72, -9.14, "Europe/Lisbon", confidence="synthetic")
    q = WeatherQuery(
        product=WeatherDataProduct.LIVE_FORECAST,
        location=loc,
        variables=("temperature_2m", "relative_humidity_2m"),
    )
    payload = {
        "timezone": "Europe/Lisbon",
        "utc_offset_seconds": 3600,
        "hourly": {
            "time": ["2014-06-01T00:00", "2014-06-01T01:00", "2014-06-01T02:00"],
            "temperature_2m": [18.0, 17.5, 17.0],
            "relative_humidity_2m": [70.0, 72.0, 74.0],
        },
    }
    fetch = WeatherFetchResult(
        provider="open_meteo",
        endpoint="https://api.open-meteo.com/v1/forecast",
        query=q,
        payload=payload,
        retrieval_timestamp="2014-05-31T23:00:00+00:00",
        response_sha256="abc",
        status_code=200,
        from_cache=False,
        attribution="Open-Meteo",
    )
    df = parse_open_meteo_response(fetch, forecast_initialization_timestamp="2014-05-31T22:00:00")
    assert len(df) == 3
    # Europe/Lisbon in June is UTC+1 -> 00:00 local == 23:00 UTC previous day
    assert df["timestamp"].iloc[0] == pd.Timestamp("2014-05-31 23:00:00")
    assert df["forecast_lead_hours"].iloc[0] == 1.0

    rep = validate_weather_df(df, expected_variables=("temperature_2m", "relative_humidity_2m"))
    assert rep.overall_status == CheckStatus.PASS
    out_path = rep.save(tmp_path / "weather_data_quality.json")
    assert out_path.exists()


def test_validate_weather_catches_out_of_bounds() -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2014-01-01", periods=2, freq="1h"),
            "location_id": ["loc1", "loc1"],
            "timezone": ["UTC", "UTC"],
            "temperature_2m": [20.0, 150.0],  # 150C out of physical bounds
            "relative_humidity_2m": [50.0, 60.0],
        }
    )
    rep = validate_weather_df(df, expected_variables=("temperature_2m", "relative_humidity_2m"))
    assert rep.overall_status == CheckStatus.FAIL
