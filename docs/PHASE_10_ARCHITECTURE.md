# EnergiCore Phase 10 — Production Architecture

## 1. Architectural Overview

EnergiCore preserves its modular single-service FastAPI + file-backed operational state architecture (`RLock` + `flock` + atomic JSON) and TimesFM 2.5 subprocess isolation, hardened for reproducible deployment, real telemetry integration readiness, bounded failure recovery, and operational observability.

```
Telemetry Sources (CSV / HTTP API / Synthetic Fixture)
       |
       v
Ingestion Adapters (CSVTelemetryAdapter, HTTPTelemetryAdapter, SyntheticTelemetryAdapter)
  - Configurable column/unit mapping, timeouts, source provenance (is_synthetic)
       |
       v
Schema & Data Validation + Idempotent Batch Tracker
  - Strict/Permissive validation, batch SHA-256 idempotency, accepted/rejected/skipped/duplicate/delayed
       |
       v
UTC Timestamp Alignment (align_telemetry_timestamps)
  - DST-safe localization, duplicate resolution, explicit missing-interval exposure
       |
       v
Causal Feature Engineering (build_workload_aware_features)
       |
       v
Forecasting Pipeline & Orchestrator
  - ForecastOrchestrator (QUEUED -> RUNNING -> COMPLETED / FAILED / CANCELLED)
  - Bounded retries, timeouts, startup stale-run recovery, TimesFM subprocess isolation
       |
       v
Forecast Evaluation & Regime Breakdown
       |
       v
Hardened FastAPI Layer (/health/*, /telemetry/*, /ops/*, /forecast/*, /observability/*)
  - RuntimeConfig validation, CORS, body-size limit, rate limiter, optional API key, X-Request-ID
       |
       v
Operational Observability (Prometheus metrics, structured JSON logs, OpenTelemetry spans)
```

## 2. Service Boundaries & Responsibilities

- **`energicore-api` (FastAPI + Uvicorn):** Serves synchronous inference, telemetry validation/forecasting, operational orchestration (`/ops/*`), health/readiness probes (`/health/live`, `/health/ready`, `/health/detailed`), and Prometheus `/observability/metrics`. Persists operational state in `/app/data/operations` (Docker named volume `energicore_operations`).
- **`prometheus`:** Scrapes `energicore-api:8000/observability/metrics` on a 15s interval after `energicore-api` passes its healthcheck.
- **`grafana`:** Visualizes `monitoring/grafana/dashboards/energicore_overview.json` backed by Prometheus.

## 3. Data Provenance & 600 MW Scope Boundary

Every ingestion report and API response carries explicit `is_synthetic`, `source_id`/`source_identifier`, `source_type`, `schema_version`, and `ingestion_timestamp` metadata. Simulated/synthetic benchmarks must never be presented as validated 600 MW production outcomes.
