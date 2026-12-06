"""FastAPI HTTP observability middleware for tracing, latency metrics, and safe errors."""

from __future__ import annotations

import logging
import time
from typing import Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from energicore.observability.metrics import ObservabilityMetrics
from energicore.observability.tracing import get_tracer

logger = logging.getLogger("energicore.http")


class ObservabilityMiddleware(BaseHTTPMiddleware):
    """Instruments all HTTP requests with OpenTelemetry spans and Prometheus metrics."""

    def __init__(self, app: Callable, metrics: ObservabilityMetrics) -> None:
        super().__init__(app)
        self.metrics = metrics
        self.tracer = get_tracer("energicore.http")

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        route_path = request.url.path
        method = request.method
        self.metrics.http_active_requests.inc()
        t0 = time.perf_counter()
        status_code = 500

        with self.tracer.start_as_current_span("http.request") as span:
            span.set_attribute("http.request.method", method)
            span.set_attribute("http.route", route_path)
            try:
                response = await call_next(request)
                status_code = response.status_code
                span.set_attribute("http.response.status_code", status_code)
                return response
            except Exception:
                logger.exception("Unhandled exception on %s %s", method, route_path)
                span.set_attribute("http.response.status_code", 500)
                return JSONResponse(
                    status_code=500,
                    content={"detail": "Internal server error."},
                )
            finally:
                duration_s = time.perf_counter() - t0
                self.metrics.http_active_requests.dec()
                self.metrics.record_http_request(method, route_path, status_code, duration_s)
