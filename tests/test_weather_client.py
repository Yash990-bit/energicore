"""Tests for Open-Meteo client, error handling, caching, and location validation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from energicore.weather.base import WeatherQuery
from energicore.weather.open_meteo_client import OpenMeteoAPIError, OpenMeteoClient
from energicore.weather.weather_cache import WeatherCache
from energicore.weather.weather_schema import WeatherDataProduct, WeatherLocation


def _sample_location() -> WeatherLocation:
    return WeatherLocation(
        location_id="test_loc",
        latitude=38.7223,
        longitude=-9.1393,
        timezone="UTC",
        confidence="synthetic_test",
    )


def _sample_payload() -> dict:
    return {
        "latitude": 38.72,
        "longitude": -9.14,
        "timezone": "UTC",
        "utc_offset_seconds": 0,
        "hourly": {
            "time": ["2014-01-01T00:00", "2014-01-01T01:00"],
            "temperature_2m": [12.0, 11.5],
            "relative_humidity_2m": [75.0, 78.0],
        },
    }


def test_unset_location_rejected() -> None:
    loc = WeatherLocation(location_id="unset", latitude=None, longitude=None, timezone=None)
    with pytest.raises(ValueError, match="unset coordinates"):
        loc.validate()


def test_open_meteo_fetch_and_cache_hit(tmp_path: Path) -> None:
    session = MagicMock()
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = _sample_payload()
    session.get.return_value = resp

    cache = WeatherCache(tmp_path / "cache")
    client = OpenMeteoClient(cache=cache, session=session, backoff_seconds=0.01)
    q = WeatherQuery(
        product=WeatherDataProduct.HISTORICAL_REANALYSIS,
        location=_sample_location(),
        variables=("temperature_2m", "relative_humidity_2m"),
        start_date="2014-01-01",
        end_date="2014-01-01",
    )
    r1 = client.fetch_historical_weather(q)
    assert r1.from_cache is False
    assert session.get.call_count == 1

    r2 = client.fetch_historical_weather(q)
    assert r2.from_cache is True
    assert r2.response_sha256 == r1.response_sha256
    assert session.get.call_count == 1


def test_open_meteo_retries_on_500_then_succeeds() -> None:
    session = MagicMock()
    r_err = MagicMock(status_code=503, text="Service Unavailable")
    r_ok = MagicMock(status_code=200)
    r_ok.json.return_value = _sample_payload()
    session.get.side_effect = [r_err, r_ok]

    client = OpenMeteoClient(max_retries=2, backoff_seconds=0.001, session=session)
    q = WeatherQuery(
        product=WeatherDataProduct.LIVE_FORECAST,
        location=_sample_location(),
        variables=("temperature_2m",),
    )
    res = client.fetch_live_forecast(q)
    assert res.status_code == 200
    assert session.get.call_count == 2


def test_open_meteo_api_error_and_timeout() -> None:
    session = MagicMock()
    r_api_err = MagicMock(status_code=200)
    r_api_err.json.return_value = {"error": True, "reason": "Invalid parameter"}
    session.get.return_value = r_api_err

    client = OpenMeteoClient(max_retries=1, session=session)
    q = WeatherQuery(product=WeatherDataProduct.LIVE_FORECAST, location=_sample_location())
    with pytest.raises(OpenMeteoAPIError, match="Invalid parameter"):
        client.fetch_live_forecast(q)

    session.get.side_effect = requests.Timeout("timed out")
    with pytest.raises(OpenMeteoAPIError, match="failed after"):
        client.fetch_live_forecast(q)


def test_run_weather_ingestion_end_to_end_mocked(tmp_path: Path) -> None:
    import yaml
    from energicore.weather.weather_pipeline import run_weather_ingestion

    cfg_path = tmp_path / "weather_config.yaml"
    cfg = {
        "weather": {
            "enabled": True,
            "provider": "open_meteo",
            "location": {
                "location_id": "proxy_test",
                "latitude": 38.7223,
                "longitude": -9.1393,
                "timezone": "UTC",
                "confidence": "synthetic",
            },
            "endpoints": {
                "forecast": "https://api.open-meteo.com/v1/forecast",
                "historical_weather": "https://archive-api.open-meteo.com/v1/archive",
                "historical_forecast": "https://historical-forecast-api.open-meteo.com/v1/forecast",
            },
            "variables": ["temperature_2m", "relative_humidity_2m"],
            "degree_days": {"cooling_base_temperature_c": 22.0, "heating_base_temperature_c": 18.0},
            "request": {"timeout_seconds": 10, "max_retries": 1, "backoff_seconds": 0.1},
            "storage": {
                "raw_path": "data/external/weather/raw",
                "processed_path": "data/external/weather/processed",
                "metadata_path": "data/external/weather/metadata",
                "cache_path": "data/external/weather/cache",
            },
        }
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    session = MagicMock()
    resp = MagicMock(status_code=200)
    resp.json.return_value = _sample_payload()
    session.get.return_value = resp
    client = OpenMeteoClient(cache=WeatherCache(tmp_path / "cache"), session=session)

    df, out_parquet = run_weather_ingestion(
        product=WeatherDataProduct.HISTORICAL_REANALYSIS,
        start_date="2014-01-01",
        end_date="2014-01-01",
        config_path=cfg_path,
        project_root=tmp_path,
        client=client,
    )
    assert len(df) == 2
    assert out_parquet.exists()
    assert (tmp_path / "reports" / "weather" / "weather_data_quality.json").exists()
