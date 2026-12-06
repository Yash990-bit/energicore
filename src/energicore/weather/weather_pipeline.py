"""Weather configuration loading and end-to-end weather ingestion pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from energicore.config.settings import get_project_root
from energicore.utils.logging_config import get_logger
from energicore.weather.base import WeatherFetchResult, WeatherQuery
from energicore.weather.open_meteo_client import OpenMeteoClient
from energicore.weather.response_parser import parse_open_meteo_response
from energicore.weather.weather_cache import WeatherCache
from energicore.weather.weather_schema import WeatherDataProduct, WeatherLocation
from energicore.weather.weather_validation import validate_weather_df

logger = get_logger("weather.pipeline")


def load_weather_config(
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load and validate configs/weather_config.yaml."""
    root = Path(project_root).resolve() if project_root else get_project_root()
    cfg_file = Path(config_path) if config_path else root / "configs" / "weather_config.yaml"
    if not cfg_file.is_absolute():
        cfg_file = (root / cfg_file).resolve()
    if not cfg_file.exists():
        raise FileNotFoundError(f"Weather config not found: {cfg_file}")

    raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    w = raw["weather"]
    if w["provider"] != "open_meteo":
        raise ValueError(f"Unsupported weather provider: {w['provider']}")
    dd = w["degree_days"]
    if float(dd["cooling_base_temperature_c"]) < float(dd["heating_base_temperature_c"]):
        raise ValueError("cooling_base_temperature_c should be >= heating_base_temperature_c.")
    w["_project_root"] = str(root)
    return w


def location_from_config(weather_cfg: dict[str, Any]) -> WeatherLocation:
    """Build and validate WeatherLocation from weather_config."""
    loc = weather_cfg["location"]
    location = WeatherLocation(
        location_id=str(loc["location_id"]),
        latitude=loc.get("latitude"),
        longitude=loc.get("longitude"),
        timezone=loc.get("timezone"),
        elevation_m=loc.get("elevation_m"),
        provenance=loc.get("provenance"),
        confidence=str(loc.get("confidence", "unknown")),
    )
    location.validate()
    return location


def run_weather_ingestion(
    product: WeatherDataProduct,
    start_date: str | None = None,
    end_date: str | None = None,
    forecast_days: int = 2,
    config_path: str | Path | None = None,
    project_root: str | Path | None = None,
    client: OpenMeteoClient | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Download, parse, validate, and persist weather data to Parquet + quality JSON."""
    w_cfg = load_weather_config(config_path=config_path, project_root=project_root)
    root = Path(w_cfg["_project_root"])
    location = location_from_config(w_cfg)

    storage = w_cfg["storage"]
    raw_dir = root / storage["raw_path"]
    proc_dir = root / storage["processed_path"]
    meta_dir = root / storage["metadata_path"]
    cache_dir = root / storage["cache_path"]
    for d in [raw_dir, proc_dir, meta_dir, cache_dir]:
        d.mkdir(parents=True, exist_ok=True)

    if client is None:
        endpoints = {
            WeatherDataProduct.HISTORICAL_REANALYSIS: w_cfg["endpoints"]["historical_weather"],
            WeatherDataProduct.HISTORICAL_FORECAST: w_cfg["endpoints"]["historical_forecast"],
            WeatherDataProduct.LIVE_FORECAST: w_cfg["endpoints"]["forecast"],
        }
        req = w_cfg["request"]
        client = OpenMeteoClient(
            endpoints=endpoints,
            timeout_seconds=int(req["timeout_seconds"]),
            max_retries=int(req["max_retries"]),
            backoff_seconds=float(req["backoff_seconds"]),
            cache=WeatherCache(cache_dir),
        )

    query = WeatherQuery(
        product=product,
        location=location,
        variables=tuple(w_cfg["variables"]),
        start_date=start_date,
        end_date=end_date,
        forecast_days=forecast_days,
    )

    if product == WeatherDataProduct.HISTORICAL_REANALYSIS:
        fetch_res: WeatherFetchResult = client.fetch_historical_weather(query)
    elif product == WeatherDataProduct.HISTORICAL_FORECAST:
        fetch_res = client.fetch_historical_forecast(query)
    else:
        fetch_res = client.fetch_live_forecast(query)

    # Preserve raw JSON and metadata
    raw_file = raw_dir / f"{location.location_id}_{product.value}.json"
    raw_file.write_text(json.dumps(fetch_res.payload, indent=2), encoding="utf-8")

    df = parse_open_meteo_response(fetch_res)
    val_report = validate_weather_df(df, expected_variables=tuple(w_cfg["variables"]))
    val_report.save(root / "reports" / "weather" / "weather_data_quality.json")

    out_parquet = proc_dir / f"{location.location_id}_{product.value}.parquet"
    df.to_parquet(out_parquet, index=False)

    meta_file = meta_dir / f"{location.location_id}_{product.value}_metadata.json"
    meta_file.write_text(
        json.dumps(
            {
                "provider": fetch_res.provider,
                "endpoint": fetch_res.endpoint,
                "product": product.value,
                "location": location.__dict__,
                "retrieval_timestamp": fetch_res.retrieval_timestamp,
                "response_sha256": fetch_res.response_sha256,
                "from_cache": fetch_res.from_cache,
                "attribution": fetch_res.attribution,
                "validation_status": val_report.overall_status.value,
                "rows": len(df),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Saved processed weather Parquet to %s (%d rows).", out_parquet, len(df))
    return df, out_parquet
