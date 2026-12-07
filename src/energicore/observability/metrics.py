"""Bounded-cardinality Prometheus & OpenTelemetry-aligned application metrics."""

from __future__ import annotations

from typing import Any

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)


class ObservabilityMetrics:
    """Isolated CollectorRegistry metrics container for HTTP, forecasting, uncertainty, and ops."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()

        # HTTP metrics
        self.http_requests_total = Counter(
            "energicore_http_requests_total",
            "Total HTTP requests processed",
            ["method", "route", "status_code"],
            registry=self.registry,
        )
        self.http_request_duration_seconds = Histogram(
            "energicore_http_request_duration_seconds",
            "HTTP request latency in seconds",
            ["method", "route"],
            registry=self.registry,
        )
        self.http_active_requests = Gauge(
            "energicore_http_active_requests",
            "Currently active HTTP requests",
            registry=self.registry,
        )

        # Forecasting metrics
        self.forecast_requests_total = Counter(
            "energicore_forecast_requests_total",
            "Forecast requests by model and outcome",
            ["model", "status"],
            registry=self.registry,
        )
        self.forecast_inference_duration_seconds = Histogram(
            "energicore_forecast_inference_duration_seconds",
            "Model inference duration in seconds",
            ["model"],
            registry=self.registry,
        )
        self.weather_fallbacks_total = Counter(
            "energicore_weather_fallbacks_total",
            "Count of weather-unavailable demand-only fallbacks",
            ["model"],
            registry=self.registry,
        )

        # Uncertainty & operations metrics
        self.uncertainty_mean_interval_width = Gauge(
            "energicore_uncertainty_mean_interval_width_kwh",
            "Latest 24h mean prediction interval width (kWh)",
            ["model"],
            registry=self.registry,
        )
        self.operations_alerts_total = Counter(
            "energicore_operations_alerts_total",
            "Operational alerts emitted by type and severity",
            ["alert_type", "severity"],
            registry=self.registry,
        )

        # Phase 7 offline external validation metrics (bounded labels, separate from HTTP traffic)
        self.external_validation_runs_total = Counter(
            "energicore_external_validation_runs_total",
            "Offline external validation runs by dataset, model, and status",
            ["dataset", "model", "status"],
            registry=self.registry,
        )
        self.external_validation_duration_seconds = Histogram(
            "energicore_external_validation_duration_seconds",
            "Offline external validation execution duration in seconds",
            ["dataset"],
            registry=self.registry,
        )

        # Phase 8 production operational metrics (strictly bounded labels)
        self.ingestion_events_total = Counter(
            "energicore_ingestion_events_total",
            "Production ingestion outcomes by dataset and status",
            ["dataset", "status"],
            registry=self.registry,
        )
        self.data_freshness_hours = Gauge(
            "energicore_data_freshness_hours",
            "Latest data staleness in hours by dataset",
            ["dataset"],
            registry=self.registry,
        )
        self.active_forecast_runs = Gauge(
            "energicore_active_forecast_runs",
            "Currently active (QUEUED/RUNNING) forecast runs",
            registry=self.registry,
        )
        self.fallback_events_total = Counter(
            "energicore_fallback_events_total",
            "Forecast fallback and safe-failure events by original model and outcome",
            ["original_model", "status"],
            registry=self.registry,
        )
        self.drift_events_total = Counter(
            "energicore_drift_events_total",
            "Production drift detection events by dataset and severity",
            ["dataset", "severity"],
            registry=self.registry,
        )
        self.operator_reviews_total = Counter(
            "energicore_operator_reviews_total",
            "Human-in-the-loop decision reviews by action",
            ["action"],
            registry=self.registry,
        )

        # Phase 9 telemetry metrics (strictly bounded labels)
        self.telemetry_ingestions_total = Counter(
            "energicore_telemetry_ingestions_total",
            "Telemetry ingestions by validation mode and synthetic flag",
            ["validation_mode", "is_synthetic"],
            registry=self.registry,
        )
        self.telemetry_forecasts_total = Counter(
            "energicore_telemetry_forecasts_total",
            "Facility telemetry forecasts by model and status",
            ["model", "status"],
            registry=self.registry,
        )

        # Phase 10 production observability metrics (strictly bounded labels)
        self.telemetry_batches_total = Counter(
            "energicore_telemetry_batches_total",
            "Telemetry ingestion batches by source type and status",
            ["source_type", "status"],
            registry=self.registry,
        )
        self.telemetry_records_total = Counter(
            "energicore_telemetry_records_total",
            "Telemetry records processed by outcome",
            ["outcome"],
            registry=self.registry,
        )
        self.telemetry_ingestion_duration_seconds = Histogram(
            "energicore_telemetry_ingestion_duration_seconds",
            "Telemetry ingestion duration in seconds",
            ["source_type"],
            registry=self.registry,
        )
        self.telemetry_data_freshness_hours = Gauge(
            "energicore_telemetry_data_freshness_hours",
            "Latest telemetry data freshness in hours by source type",
            ["source_type"],
            registry=self.registry,
        )
        self.forecast_jobs_total = Counter(
            "energicore_forecast_jobs_total",
            "Orchestrated forecast jobs by model and terminal status",
            ["model", "status"],
            registry=self.registry,
        )
        self.forecast_job_duration_seconds = Histogram(
            "energicore_forecast_job_duration_seconds",
            "Orchestrated forecast job duration in seconds",
            ["model"],
            registry=self.registry,
        )

    def record_http_request(self, method: str, route: str, status_code: int, duration_s: float) -> None:
        self.http_requests_total.labels(
            method=method, route=route, status_code=str(status_code)
        ).inc()
        self.http_request_duration_seconds.labels(method=method, route=route).observe(duration_s)

    def record_forecast_execution(
        self,
        model: str,
        duration_s: float,
        success: bool,
        fallback_used: bool = False,
        mean_interval_width: float | None = None,
    ) -> None:
        status = "success" if success else "error"
        self.forecast_requests_total.labels(model=model, status=status).inc()
        if success:
            self.forecast_inference_duration_seconds.labels(model=model).observe(duration_s)
        if fallback_used:
            self.weather_fallbacks_total.labels(model=model).inc()
        if mean_interval_width is not None:
            self.uncertainty_mean_interval_width.labels(model=model).set(mean_interval_width)

    def record_telemetry_batch(
        self,
        source_type: str,
        status: str,
        duration_s: float,
        accepted: int = 0,
        rejected: int = 0,
        skipped: int = 0,
        duplicate: int = 0,
        delayed: int = 0,
        freshness_hours: float | None = None,
    ) -> None:
        """Safely record bounded-cardinality telemetry batch metrics."""
        try:
            self.telemetry_batches_total.labels(source_type=source_type, status=status).inc()
            self.telemetry_ingestion_duration_seconds.labels(source_type=source_type).observe(max(0.0, duration_s))
            for outcome, count in (
                ("accepted", accepted),
                ("rejected", rejected),
                ("skipped", skipped),
                ("duplicate", duplicate),
                ("delayed", delayed),
            ):
                if count > 0:
                    self.telemetry_records_total.labels(outcome=outcome).inc(count)
            if freshness_hours is not None:
                self.telemetry_data_freshness_hours.labels(source_type=source_type).set(max(0.0, freshness_hours))
        except Exception:
            pass

    def record_forecast_job(self, model: str, status: str, duration_s: float) -> None:
        """Safely record bounded-cardinality forecast job metrics."""
        try:
            self.forecast_jobs_total.labels(model=model, status=status).inc()
            self.forecast_job_duration_seconds.labels(model=model).observe(max(0.0, duration_s))
        except Exception:
            pass

    def render_prometheus(self) -> bytes:
        return generate_latest(self.registry)

    def summary_snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of collected metric families."""
        families = []
        for metric in self.registry.collect():
            sample_count = len(metric.samples)
            families.append({"name": metric.name, "type": metric.type, "samples": sample_count})
        return {"metric_families": families, "total_families": len(families)}
