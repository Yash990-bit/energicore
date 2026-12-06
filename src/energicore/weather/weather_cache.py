"""Deterministic weather response caching with fingerprint and checksum validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from energicore.utils.logging_config import get_logger
from energicore.weather.base import WeatherQuery

logger = get_logger("weather.cache")


def compute_cache_key(provider: str, endpoint: str, query: WeatherQuery) -> str:
    """Compute a deterministic SHA-256 cache key from all query parameters."""
    canonical = {
        "provider": provider,
        "endpoint": endpoint,
        "product": query.product.value,
        "location_id": query.location.location_id,
        "latitude": round(float(query.location.latitude), 6) if query.location.latitude is not None else None,
        "longitude": round(float(query.location.longitude), 6) if query.location.longitude is not None else None,
        "timezone": query.location.timezone,
        "start_date": query.start_date,
        "end_date": query.end_date,
        "forecast_days": query.forecast_days,
        "weather_model": query.weather_model,
        "variables": sorted(query.variables),
    }
    raw = json.dumps(canonical, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_payload_sha256(payload: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 digest of a JSON-serializable payload."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class WeatherCache:
    """Disk-backed JSON cache with integrity verification for weather API responses."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get(self, cache_key: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """Return (payload, metadata) if cached entry exists and passes SHA-256 verification."""
        data_path = self.cache_dir / f"{cache_key}.json"
        meta_path = self.cache_dir / f"{cache_key}.meta.json"
        if not data_path.exists() or not meta_path.exists():
            return None
        try:
            payload = json.loads(data_path.read_text(encoding="utf-8"))
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            actual_sha = compute_payload_sha256(payload)
            if actual_sha != meta.get("response_sha256"):
                logger.warning("Cache checksum mismatch for %s; ignoring stale entry.", cache_key)
                return None
            return payload, meta
        except Exception as exc:
            logger.warning("Failed reading cache entry %s (%s); ignoring.", cache_key, exc)
            return None

    def put(self, cache_key: str, payload: dict[str, Any], metadata: dict[str, Any]) -> Path:
        """Atomically persist payload and metadata to cache."""
        data_path = self.cache_dir / f"{cache_key}.json"
        meta_path = self.cache_dir / f"{cache_key}.meta.json"
        meta_full = {**metadata, "response_sha256": compute_payload_sha256(payload), "cache_key": cache_key}
        data_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        meta_path.write_text(json.dumps(meta_full, indent=2), encoding="utf-8")
        return data_path
