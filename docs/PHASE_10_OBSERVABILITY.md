# EnergiCore Phase 10 — Production Observability

## 1. Prometheus Metrics (`src/energicore/observability/metrics.py`)

Existing Phase 6–9 metrics are preserved. Phase 10 adds bounded-cardinality metrics on the isolated `CollectorRegistry` exposed at `GET /observability/metrics`:

- `energicore_telemetry_batches_total{source_type, status}` — Ingestion batch outcomes (`accepted`, `rejected`).
- `energicore_telemetry_records_total{outcome}` — Record counts by outcome (`accepted`, `rejected`, `skipped`, `duplicate`, `delayed`).
- `energicore_telemetry_ingestion_duration_seconds{source_type}` — Ingestion latency histogram.
- `energicore_telemetry_data_freshness_hours{source_type}` — Latest telemetry staleness gauge in hours.
- `energicore_forecast_jobs_total{model, status}` — Orchestrated forecast job outcomes (`COMPLETED`, `FAILED`).
- `energicore_forecast_job_duration_seconds{model}` — Orchestrated forecast job duration histogram.

Helper methods `record_telemetry_batch(...)` and `record_forecast_job(...)` catch observability exceptions so metric errors never crash forecasting or ingestion.

## 2. Tracing, Request Correlation & Health Endpoints

- `ObservabilityMiddleware` creates OpenTelemetry spans (`http.request`) and records HTTP request latency/status counts.
- `RequestHardeningMiddleware` (`src/energicore/api/security.py`) propagates or generates `X-Request-ID` on every response.
- `/health/live`, `/health/ready`, and `/health/detailed` expose non-sensitive health and `runtime_config.redacted_summary()` without leaking secrets or filesystem paths.
