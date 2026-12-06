"""Parse Open-Meteo JSON payloads into canonical weather DataFrames with timezone alignment."""

from __future__ import annotations

import pandas as pd

from energicore.weather.base import WeatherFetchResult
from energicore.weather.weather_schema import (
    PRIMARY_WEATHER_VARIABLES,
    PROCESSED_WEATHER_COLUMNS,
    WeatherDataProduct,
)


def parse_open_meteo_response(
    fetch_result: WeatherFetchResult,
    forecast_initialization_timestamp: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Convert an Open-Meteo WeatherFetchResult into the canonical processed weather DataFrame."""
    payload = fetch_result.payload
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise ValueError("Payload missing 'hourly.time'.")

    raw_times = hourly["time"]
    if not raw_times:
        raise ValueError("Open-Meteo returned empty 'hourly.time' array.")

    n_rows = len(raw_times)
    tz_name = str(payload.get("timezone") or fetch_result.query.location.timezone or "UTC")
    utc_offset = int(payload.get("utc_offset_seconds", 0))

    orig_ts = pd.to_datetime(raw_times, errors="coerce")
    # Convert to canonical UTC-aligned naive timestamp if timezone is non-UTC, preserving original_timestamp
    if tz_name.upper() not in {"UTC", "GMT", "ETC/UTC"}:
        try:
            localized = orig_ts.tz_localize(tz_name, ambiguous="NaT", nonexistent="shift_forward")
            utc_ts = localized.tz_convert("UTC").tz_localize(None)
        except Exception:
            utc_ts = orig_ts - pd.to_timedelta(utc_offset, unit="s")
    else:
        utc_ts = orig_ts

    data: dict[str, object] = {
        "timestamp": utc_ts,
        "original_timestamp": orig_ts,
        "timezone": [tz_name] * n_rows,
        "utc_offset_seconds": [utc_offset] * n_rows,
        "location_id": [fetch_result.query.location.location_id] * n_rows,
    }

    for var in PRIMARY_WEATHER_VARIABLES:
        if var in hourly:
            vals = pd.to_numeric(hourly[var], errors="coerce")
            if len(vals) != n_rows:
                raise ValueError(f"Variable '{var}' length {len(vals)} != time length {n_rows}.")
            data[var] = vals.astype("float64")
        else:
            data[var] = pd.Series([float("nan")] * n_rows, dtype="float64")

    data["provider"] = [fetch_result.provider] * n_rows
    data["weather_model"] = [fetch_result.query.weather_model or "best_match"] * n_rows
    data["data_product_type"] = [fetch_result.query.product.value] * n_rows
    data["retrieval_timestamp"] = [fetch_result.retrieval_timestamp] * n_rows

    init_ts = (
        pd.Timestamp(forecast_initialization_timestamp)
        if forecast_initialization_timestamp is not None
        else (
            pd.Timestamp(fetch_result.retrieval_timestamp).floor("1h")
            if fetch_result.query.product != WeatherDataProduct.HISTORICAL_REANALYSIS
            else pd.NaT
        )
    )
    data["forecast_initialization_timestamp"] = [init_ts] * n_rows
    if pd.notna(init_ts):
        init_naive = init_ts.tz_localize(None) if init_ts.tzinfo is not None else init_ts
        lead_hours = ((pd.Series(utc_ts) - init_naive).dt.total_seconds() / 3600.0).astype("float64")
        data["forecast_lead_hours"] = lead_hours
    else:
        data["forecast_lead_hours"] = pd.Series([float("nan")] * n_rows, dtype="float64")

    df = pd.DataFrame(data)
    return df[list(PROCESSED_WEATHER_COLUMNS)]
