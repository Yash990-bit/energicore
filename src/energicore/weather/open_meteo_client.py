"""Open-Meteo HTTP client with retries, backoff, error parsing, and caching."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import requests

from energicore.utils.logging_config import get_logger
from energicore.weather.base import WeatherFetchResult, WeatherProvider, WeatherQuery
from energicore.weather.weather_cache import WeatherCache, compute_cache_key, compute_payload_sha256
from energicore.weather.weather_schema import WeatherDataProduct

logger = get_logger("weather.open_meteo")

DEFAULT_ENDPOINTS: dict[WeatherDataProduct, str] = {
    WeatherDataProduct.HISTORICAL_REANALYSIS: "https://archive-api.open-meteo.com/v1/archive",
    WeatherDataProduct.HISTORICAL_FORECAST: "https://historical-forecast-api.open-meteo.com/v1/forecast",
    WeatherDataProduct.LIVE_FORECAST: "https://api.open-meteo.com/v1/forecast",
}


class OpenMeteoAPIError(RuntimeError):
    """Raised when Open-Meteo returns an explicit API error payload or HTTP failure."""


class OpenMeteoClient(WeatherProvider):
    """Reliable Open-Meteo weather client supporting reanalysis, forecast archive, and live forecasts."""

    provider_name = "open_meteo"
    attribution = "Weather data by Open-Meteo.com (https://open-meteo.com/) — CC BY 4.0"

    def __init__(
        self,
        endpoints: dict[WeatherDataProduct, str] | None = None,
        timeout_seconds: int = 30,
        max_retries: int = 3,
        backoff_seconds: float = 2.0,
        cache: WeatherCache | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.endpoints = endpoints or dict(DEFAULT_ENDPOINTS)
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.cache = cache
        self.session = session or requests.Session()

    def _build_params(self, query: WeatherQuery) -> dict[str, Any]:
        query.location.validate()
        if not query.variables:
            raise ValueError("At least one weather variable must be requested.")

        params: dict[str, Any] = {
            "latitude": float(query.location.latitude),
            "longitude": float(query.location.longitude),
            "hourly": ",".join(query.variables),
            "timezone": query.location.timezone,
        }
        if query.product in {
            WeatherDataProduct.HISTORICAL_REANALYSIS,
            WeatherDataProduct.HISTORICAL_FORECAST,
        }:
            if not query.start_date or not query.end_date:
                raise ValueError(f"{query.product.value} requires start_date and end_date.")
            params["start_date"] = query.start_date
            params["end_date"] = query.end_date
        else:
            params["forecast_days"] = int(query.forecast_days)

        if query.weather_model:
            params["models"] = query.weather_model
        return params

    def _request_with_retries(self, endpoint: str, params: dict[str, Any]) -> tuple[dict[str, Any], int]:
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.get(
                    endpoint,
                    params=params,
                    timeout=(min(10, self.timeout_seconds), self.timeout_seconds),
                )
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise requests.HTTPError(
                        f"Retryable HTTP {resp.status_code}: {resp.text[:200]}", response=resp
                    )
                if resp.status_code >= 400:
                    raise OpenMeteoAPIError(
                        f"Open-Meteo HTTP {resp.status_code}: {resp.text[:300]}"
                    )

                try:
                    payload = resp.json()
                except ValueError as exc:
                    raise OpenMeteoAPIError(f"Invalid JSON from Open-Meteo: {exc}") from exc

                if not isinstance(payload, dict) or not payload:
                    raise OpenMeteoAPIError("Empty or non-object JSON response from Open-Meteo.")
                if payload.get("error"):
                    raise OpenMeteoAPIError(
                        f"Open-Meteo API error: {payload.get('reason', 'unknown error')}"
                    )
                if "hourly" not in payload or "time" not in payload["hourly"]:
                    raise OpenMeteoAPIError("Open-Meteo response missing 'hourly.time' field.")

                return payload, resp.status_code
            except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
                last_exc = exc
                if attempt == self.max_retries:
                    break
                sleep_s = self.backoff_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "Open-Meteo request attempt %d/%d failed (%s); retrying in %.1fs.",
                    attempt,
                    self.max_retries,
                    exc,
                    sleep_s,
                )
                time.sleep(sleep_s)

        raise OpenMeteoAPIError(
            f"Open-Meteo request failed after {self.max_retries} attempts: {last_exc}"
        ) from last_exc

    def _fetch(self, query: WeatherQuery, use_cache: bool = True) -> WeatherFetchResult:
        endpoint = self.endpoints[query.product]
        params = self._build_params(query)
        cache_key = compute_cache_key(self.provider_name, endpoint, query)

        # Do not serve stale cache for live forecasts unless explicitly requested; cache historical products
        if use_cache and self.cache is not None and query.product != WeatherDataProduct.LIVE_FORECAST:
            cached = self.cache.get(cache_key)
            if cached is not None:
                payload, meta = cached
                logger.info("Weather cache hit (%s, key=%s).", query.product.value, cache_key[:12])
                return WeatherFetchResult(
                    provider=self.provider_name,
                    endpoint=endpoint,
                    query=query,
                    payload=payload,
                    retrieval_timestamp=meta.get("retrieval_timestamp", ""),
                    response_sha256=meta["response_sha256"],
                    status_code=200,
                    from_cache=True,
                    attribution=self.attribution,
                )

        payload, status_code = self._request_with_retries(endpoint, params)
        retrieval_ts = datetime.now(timezone.utc).isoformat()
        sha = compute_payload_sha256(payload)

        if self.cache is not None and query.product != WeatherDataProduct.LIVE_FORECAST:
            self.cache.put(
                cache_key,
                payload,
                {
                    "provider": self.provider_name,
                    "endpoint": endpoint,
                    "product": query.product.value,
                    "retrieval_timestamp": retrieval_ts,
                    "attribution": self.attribution,
                },
            )

        return WeatherFetchResult(
            provider=self.provider_name,
            endpoint=endpoint,
            query=query,
            payload=payload,
            retrieval_timestamp=retrieval_ts,
            response_sha256=sha,
            status_code=status_code,
            from_cache=False,
            attribution=self.attribution,
        )

    def fetch_historical_weather(self, query: WeatherQuery) -> WeatherFetchResult:
        if query.product != WeatherDataProduct.HISTORICAL_REANALYSIS:
            raise ValueError("fetch_historical_weather requires HISTORICAL_REANALYSIS product.")
        return self._fetch(query, use_cache=True)

    def fetch_historical_forecast(self, query: WeatherQuery) -> WeatherFetchResult:
        if query.product != WeatherDataProduct.HISTORICAL_FORECAST:
            raise ValueError("fetch_historical_forecast requires HISTORICAL_FORECAST product.")
        return self._fetch(query, use_cache=True)

    def fetch_live_forecast(self, query: WeatherQuery) -> WeatherFetchResult:
        if query.product != WeatherDataProduct.LIVE_FORECAST:
            raise ValueError("fetch_live_forecast requires LIVE_FORECAST product.")
        return self._fetch(query, use_cache=False)
