"""Tests for structured JSON logging, secret redaction, and OpenTelemetry tracing."""

from __future__ import annotations

import json
import logging

import pytest
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from energicore.observability.logging import (
    StructuredJsonFormatter,
    configure_structured_logging,
    redact_dict,
)
from energicore.observability.tracing import (
    generate_correlation_id,
    init_tracing,
    traced_operation,
)


def test_redact_dict_masks_sensitive_keys_recursively() -> None:
    payload = {
        "model": "lightgbm_direct",
        "api_key": "secret-123",
        "nested": {
            "Authorization": "Bearer abc",
            "password": "hunter2",
            "safe_field": "ok",
        },
        "secret_note": "hidden",
    }
    redacted = redact_dict(payload)

    assert redacted["model"] == "lightgbm_direct"
    assert redacted["api_key"] == "***REDACTED***"
    assert redacted["nested"]["Authorization"] == "***REDACTED***"
    assert redacted["nested"]["password"] == "***REDACTED***"
    assert redacted["nested"]["safe_field"] == "ok"
    assert redacted["secret_note"] == "***REDACTED***"


def test_structured_json_formatter_outputs_valid_json_with_trace_context() -> None:
    exporter = InMemorySpanExporter()
    provider = init_tracing(
        service_name="energicore-test",
        service_version="0.6.0",
        environment="test",
        extra_exporter=exporter,
    )
    formatter = StructuredJsonFormatter(
        service_name="energicore-test",
        environment="test",
    )

    with traced_operation("test.span", attributes={"model": "lightgbm_direct"}):
        record = logging.LogRecord(
            name="energicore.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Forecast executed",
            args=(),
            exc_info=None,
        )
        record.extra_fields = {
            "correlation_id": "corr-123",
            "api_key": "should-not-leak",
        }
        formatted = formatter.format(record)

    payload = json.loads(formatted)
    assert payload["service"] == "energicore-test"
    assert payload["environment"] == "test"
    assert payload["severity"] == "INFO"
    assert payload["message"] == "Forecast executed"
    assert payload["correlation_id"] == "corr-123"
    assert payload["api_key"] == "***REDACTED***"
    assert "trace_id" in payload and len(payload["trace_id"]) == 32
    assert "span_id" in payload and len(payload["span_id"]) == 16

    provider.force_flush()
    spans = exporter.get_finished_spans()
    assert any(span.name == "test.span" for span in spans)


def test_configure_structured_logging_prevents_duplicate_handlers() -> None:
    logger1 = configure_structured_logging(level="INFO", service_name="svc", environment="test")
    handler_count_1 = len(logger1.handlers)
    logger2 = configure_structured_logging(level="DEBUG", service_name="svc", environment="test")
    handler_count_2 = len(logger2.handlers)

    assert logger1 is logger2
    assert handler_count_1 == handler_count_2 == 1


def test_traced_operation_records_exception_on_failure() -> None:
    exporter = InMemorySpanExporter()
    provider = init_tracing(
        service_name="energicore-test",
        service_version="0.6.0",
        environment="test",
        extra_exporter=exporter,
    )
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    with pytest.raises(RuntimeError, match="boom"):
        with traced_operation("failing.span", attributes={"step": "unit-test"}):
            raise RuntimeError("boom")

    provider.force_flush()
    finished = [s for s in exporter.get_finished_spans() if s.name == "failing.span"]
    assert len(finished) >= 1
    span = finished[-1]
    assert span.status.status_code.name == "ERROR"
    assert any(event.name == "exception" for event in span.events)


def test_generate_correlation_id_is_unique_non_empty() -> None:
    cid1 = generate_correlation_id()
    cid2 = generate_correlation_id()
    assert isinstance(cid1, str) and len(cid1) >= 8
    assert cid1 != cid2
