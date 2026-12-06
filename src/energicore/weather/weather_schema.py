"""Canonical weather data schemas, physical bounds, and location validation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class WeatherDataProduct(str, Enum):
    """Distinct weather data product types with different information-set semantics."""

    HISTORICAL_REANALYSIS = "historical_reanalysis"
    HISTORICAL_FORECAST = "historical_forecast"
    LIVE_FORECAST = "live_forecast"


PRIMARY_WEATHER_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "relative_humidity_2m",
    "apparent_temperature",
    "dew_point_2m",
    "precipitation",
    "rain",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
)

PHYSICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "temperature_2m": (-60.0, 60.0),
    "relative_humidity_2m": (0.0, 100.0),
    "apparent_temperature": (-70.0, 70.0),
    "dew_point_2m": (-70.0, 50.0),
    "precipitation": (0.0, 500.0),
    "rain": (0.0, 500.0),
    "cloud_cover": (0.0, 100.0),
    "wind_speed_10m": (0.0, 150.0),
    "wind_direction_10m": (0.0, 360.0),
    "wind_gusts_10m": (0.0, 200.0),
    "shortwave_radiation": (0.0, 1500.0),
    "direct_radiation": (0.0, 1500.0),
    "diffuse_radiation": (0.0, 1500.0),
}

PROCESSED_WEATHER_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "original_timestamp",
    "timezone",
    "utc_offset_seconds",
    "location_id",
    *PRIMARY_WEATHER_VARIABLES,
    "provider",
    "weather_model",
    "data_product_type",
    "retrieval_timestamp",
    "forecast_initialization_timestamp",
    "forecast_lead_hours",
)


@dataclass(frozen=True)
class WeatherLocation:
    """Validated geographic location specification for weather retrieval."""

    location_id: str
    latitude: float | None
    longitude: float | None
    timezone: str | None
    elevation_m: float | None = None
    provenance: str | None = None
    confidence: str = "unknown"

    def validate(self) -> None:
        """Raise ValueError if coordinates or timezone are unset or invalid."""
        if self.latitude is None or self.longitude is None:
            raise ValueError(
                f"Weather location '{self.location_id}' has unset coordinates "
                f"(latitude={self.latitude}, longitude={self.longitude}). "
                "Configure a verified or user-approved proxy location before requesting weather data."
            )
        if not (-90.0 <= float(self.latitude) <= 90.0):
            raise ValueError(f"Invalid latitude {self.latitude}; must be in [-90, 90].")
        if not (-180.0 <= float(self.longitude) <= 180.0):
            raise ValueError(f"Invalid longitude {self.longitude}; must be in [-180, 180].")
        if not self.timezone or not str(self.timezone).strip():
            raise ValueError(f"Weather location '{self.location_id}' requires a valid timezone.")
