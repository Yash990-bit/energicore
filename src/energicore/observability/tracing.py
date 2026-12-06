"""Idempotent OpenTelemetry SDK tracing setup and bounded-cardinality span helpers."""

from __future__ import annotations

import uuid
from contextlib import contextmanager
from typing import Any, Iterator

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import Status, StatusCode

_TRACING_INITIALIZED = False


def init_tracing(
    service_name: str = "energicore",
    service_version: str = "0.6.0",
    environment: str = "development",
    extra_exporter: SpanExporter | None = None,
) -> TracerProvider:
    """Initialize the OpenTelemetry TracerProvider idempotently (at most once)."""
    global _TRACING_INITIALIZED
    current = trace.get_tracer_provider()
    if not _TRACING_INITIALIZED or not isinstance(current, TracerProvider):
        resource = Resource.create(
            {
                "service.name": service_name,
                "service.version": service_version,
                "deployment.environment": environment,
            }
        )
        provider = TracerProvider(resource=resource)
        if extra_exporter is not None:
            provider.add_span_processor(SimpleSpanProcessor(extra_exporter))
        trace.set_tracer_provider(provider)
        _TRACING_INITIALIZED = True
        return provider

    if extra_exporter is not None:
        current.add_span_processor(SimpleSpanProcessor(extra_exporter))
    return current


def get_tracer(name: str = "energicore") -> trace.Tracer:
    return trace.get_tracer(name)


def generate_correlation_id() -> str:
    """Generate a safe correlation ID for isolated subprocesses (e.g., TimesFM)."""
    span = trace.get_current_span()
    ctx = span.get_span_context() if span is not None else None
    if ctx is not None and ctx.is_valid:
        return format(ctx.trace_id, "032x")
    return uuid.uuid4().hex


@contextmanager
def traced_operation(
    span_name: str,
    attributes: dict[str, str | int | float | bool] | None = None,
    tracer_name: str = "energicore",
) -> Iterator[trace.Span]:
    """Context manager creating a child span with bounded attributes and error status."""
    tracer = get_tracer(tracer_name)
    with tracer.start_as_current_span(span_name) as span:
        if attributes:
            for k, v in attributes.items():
                if v is not None:
                    span.set_attribute(k, v)
        try:
            yield span
        except Exception as exc:
            span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            span.record_exception(exc)
            raise
