"""Provider-agnostic weather data interface and query/response contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from energicore.weather.weather_schema import (
    PRIMARY_WEATHER_VARIABLES,
    WeatherDataProduct,
    WeatherLocation,
)


@dataclass(frozen=True)
class WeatherQuery:
    """Immutable query specification for weather data retrieval."""

    product: WeatherDataProduct
    location: WeatherLocation
    variables: tuple[str, ...] = PRIMARY_WEATHER_VARIABLES
    start_date: str | None = None
    end_date: str | None = None
    forecast_days: int = 2
    weather_model: str | None = None


@dataclass(frozen=True)
class WeatherFetchResult:
    """Raw weather API response plus full provenance metadata."""

    provider: str
    endpoint: str
    query: WeatherQuery
    payload: dict[str, Any]
    retrieval_timestamp: str
    response_sha256: str
    status_code: int
    from_cache: bool
    attribution: str


class WeatherProvider(ABC):
    """Abstract base class for external weather providers."""

    provider_name: str = "base"
    attribution: str = ""

    @abstractmethod
    def fetch_historical_weather(self, query: WeatherQuery) -> WeatherFetchResult:
        """Retrieve historical reanalysis weather for a past date range."""

    @abstractmethod
    def fetch_historical_forecast(self, query: WeatherQuery) -> WeatherFetchResult:
        """Retrieve archived historical weather forecasts."""

    @abstractmethod
    def fetch_live_forecast(self, query: WeatherQuery) -> WeatherFetchResult:
        """Retrieve current live weather forecast."""
