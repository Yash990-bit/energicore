"""Structured JSON logging with OpenTelemetry trace correlation and secret redaction."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

from opentelemetry import trace

DEFAULT_REDACT_KEYS = ("api_key", "token", "password", "secret", "authorization")


def redact_dict(data: dict[str, Any], redact_keys: tuple[str, ...] = DEFAULT_REDACT_KEYS) -> dict[str, Any]:
    """Recursively mask sensitive keys before logging."""
    cleaned: dict[str, Any] = {}
    for k, v in data.items():
        k_lower = str(k).lower()
        if any(rk in k_lower for rk in redact_keys):
            cleaned[k] = "***REDACTED***"
        elif isinstance(v, dict):
            cleaned[k] = redact_dict(v, redact_keys=redact_keys)
        else:
            cleaned[k] = v
    return cleaned


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON with trace/span IDs and secret redaction."""

    def __init__(
        self,
        service_name: str = "energicore",
        environment: str = "development",
        redact_keys: tuple[str, ...] = DEFAULT_REDACT_KEYS,
    ) -> None:
        super().__init__()
        self.service_name = service_name
        self.environment = environment
        self.redact_keys = redact_keys

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "severity": record.levelname,
            "service": self.service_name,
            "environment": self.environment,
            "logger": record.name,
            "message": record.getMessage(),
        }

        span = trace.get_current_span()
        ctx = span.get_span_context() if span is not None else None
        if ctx is not None and ctx.is_valid:
            payload["trace_id"] = format(ctx.trace_id, "032x")
            payload["span_id"] = format(ctx.span_id, "016x")

        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(redact_dict(extra_fields, redact_keys=self.redact_keys))

        if record.exc_info:
            payload["error_type"] = record.exc_info[0].__name__ if record.exc_info[0] else "Exception"
            payload["traceback"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def configure_structured_logging(
    level: str = "INFO",
    service_name: str = "energicore",
    environment: str = "development",
    redact_keys: tuple[str, ...] = DEFAULT_REDACT_KEYS,
) -> logging.Logger:
    """Configure the energicore logger with a single JSON stdout handler (no duplicates)."""
    logger = logging.getLogger("energicore")
    logger.setLevel(getattr(logging, level.upper()))
    logger.handlers.clear()
    logger.propagate = False

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(getattr(logging, level.upper()))
    handler.setFormatter(
        StructuredJsonFormatter(
            service_name=service_name,
            environment=environment,
            redact_keys=redact_keys,
        )
    )
    logger.addHandler(handler)
    return logger
