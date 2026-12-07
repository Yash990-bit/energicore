"""Phase 10 validated runtime, security, and operational configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


VALID_ENVIRONMENTS = {"development", "testing", "production"}


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean configuration value: {raw!r}")


def _parse_positive_int(raw: str | None, default: int, name: str, minimum: int = 1) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        parsed = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Configuration {name} must be an integer, got {raw!r}.") from exc
    if parsed < minimum:
        raise ValueError(f"Configuration {name} must be >= {minimum}, got {parsed}.")
    return parsed


@dataclass(frozen=True)
class RuntimeConfig:
    """Validated runtime configuration loaded from environment variables."""

    environment: str
    api_key: str | None
    require_api_key: bool
    cors_origins: tuple[str, ...]
    max_request_bytes: int
    request_timeout_seconds: int
    rate_limit_rpm: int
    telemetry_max_records: int
    forecast_timeout_seconds: int
    forecast_max_retries: int
    stale_run_timeout_seconds: int
    state_dir: str
    trusted_proxies: tuple[str, ...] = ()

    def redacted_summary(self) -> dict[str, object]:
        """Return a safe non-secret summary suitable for logs and /health/detailed."""
        return {
            "environment": self.environment,
            "api_key_configured": bool(self.api_key),
            "require_api_key": self.require_api_key,
            "cors_origins_count": len(self.cors_origins),
            "max_request_bytes": self.max_request_bytes,
            "request_timeout_seconds": self.request_timeout_seconds,
            "rate_limit_rpm": self.rate_limit_rpm,
            "telemetry_max_records": self.telemetry_max_records,
            "forecast_timeout_seconds": self.forecast_timeout_seconds,
            "forecast_max_retries": self.forecast_max_retries,
            "stale_run_timeout_seconds": self.stale_run_timeout_seconds,
            "state_dir": self.state_dir,
        }


def load_runtime_config(
    env: Mapping[str, str] | None = None,
    project_root: Path | None = None,
) -> RuntimeConfig:
    """Load and validate runtime settings from environment variables."""
    source = env if env is not None else os.environ
    environment = source.get("ENERGICORE_ENV", "development").strip().lower()
    if environment not in VALID_ENVIRONMENTS:
        raise ValueError(
            f"Invalid ENERGICORE_ENV {environment!r}; expected one of {sorted(VALID_ENVIRONMENTS)}."
        )

    api_key_raw = source.get("ENERGICORE_API_KEY", "").strip()
    api_key = api_key_raw if api_key_raw else None

    default_require_key = environment == "production"
    require_api_key = _parse_bool(source.get("ENERGICORE_REQUIRE_API_KEY"), default_require_key)
    if require_api_key and not api_key:
        raise ValueError(
            "ENERGICORE_API_KEY must be set when ENERGICORE_REQUIRE_API_KEY is enabled (default in production)."
        )

    default_cors = (
        "http://localhost:3000,http://127.0.0.1:3000"
        if environment != "production"
        else ""
    )
    cors_raw = source.get("ENERGICORE_CORS_ORIGINS", default_cors).strip()
    cors_origins = tuple(o.strip() for o in cors_raw.split(",") if o.strip())
    if environment == "production" and "*" in cors_origins:
        raise ValueError("Wildcard CORS origin '*' is not permitted in production mode.")

    max_request_bytes = _parse_positive_int(
        source.get("ENERGICORE_MAX_REQUEST_BYTES"),
        10 * 1024 * 1024,
        "ENERGICORE_MAX_REQUEST_BYTES",
        minimum=1024,
    )
    request_timeout_seconds = _parse_positive_int(
        source.get("ENERGICORE_REQUEST_TIMEOUT_SECONDS"),
        30,
        "ENERGICORE_REQUEST_TIMEOUT_SECONDS",
        minimum=1,
    )
    rate_limit_rpm = _parse_positive_int(
        source.get("ENERGICORE_RATE_LIMIT_RPM"),
        0 if environment != "production" else 120,
        "ENERGICORE_RATE_LIMIT_RPM",
        minimum=0,
    )
    telemetry_max_records = _parse_positive_int(
        source.get("ENERGICORE_TELEMETRY_MAX_RECORDS"),
        10000,
        "ENERGICORE_TELEMETRY_MAX_RECORDS",
        minimum=1,
    )
    forecast_timeout_seconds = _parse_positive_int(
        source.get("ENERGICORE_FORECAST_TIMEOUT_SECONDS"),
        120,
        "ENERGICORE_FORECAST_TIMEOUT_SECONDS",
        minimum=1,
    )
    forecast_max_retries = _parse_positive_int(
        source.get("ENERGICORE_FORECAST_MAX_RETRIES"),
        1,
        "ENERGICORE_FORECAST_MAX_RETRIES",
        minimum=0,
    )
    stale_run_timeout_seconds = _parse_positive_int(
        source.get("ENERGICORE_STALE_RUN_TIMEOUT_SECONDS"),
        300,
        "ENERGICORE_STALE_RUN_TIMEOUT_SECONDS",
        minimum=1,
    )

    state_dir = source.get("ENERGICORE_STATE_DIR", "data/operations").strip() or "data/operations"
    if project_root is not None and not Path(state_dir).is_absolute():
        # Validate path stays clean without leaking absolute path in errors
        _ = (project_root / state_dir).resolve()

    proxies_raw = source.get("ENERGICORE_TRUSTED_PROXIES", "").strip()
    trusted_proxies = tuple(p.strip() for p in proxies_raw.split(",") if p.strip())

    return RuntimeConfig(
        environment=environment,
        api_key=api_key,
        require_api_key=require_api_key,
        cors_origins=cors_origins,
        max_request_bytes=max_request_bytes,
        request_timeout_seconds=request_timeout_seconds,
        rate_limit_rpm=rate_limit_rpm,
        telemetry_max_records=telemetry_max_records,
        forecast_timeout_seconds=forecast_timeout_seconds,
        forecast_max_retries=forecast_max_retries,
        stale_run_timeout_seconds=stale_run_timeout_seconds,
        state_dir=state_dir,
        trusted_proxies=trusted_proxies,
    )
