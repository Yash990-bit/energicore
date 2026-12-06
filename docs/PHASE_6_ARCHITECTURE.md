# EnergiCore Phase 6 Architecture

## Overview

Phase 6 evolves EnergiCore from a point-and-interval forecasting platform (Phases 1–5) into an observable, monitorable, and container-deployable Energy Intelligence Platform while strictly preserving all Phase 1–5 forecasting contracts, chronological splits, conformal calibration artifacts, and TimesFM 2.5 subprocess isolation.

## System Boundaries & Component Map

```
FastAPI App (src/energicore/api/app.py)
  ├── ObservabilityMiddleware (src/energicore/observability/middleware.py)
  │     ├── OpenTelemetry Spans (src/energicore/observability/tracing.py)
  │     ├── Prometheus HTTP Metrics (src/energicore/observability/metrics.py)
  │     └── Safe 500 JSON Error Handling
  ├── Structured JSON Logging (src/energicore/observability/logging.py)
  │     ├── Trace/Span ID Injection
  │     └── Recursive Secret Redaction (***REDACTED***)
  ├── Health Probes (src/energicore/observability/health.py)
  │     ├── /health/live
  │     ├── /health/ready
  │     └── /health/detailed
  ├── Observability Endpoints
  │     ├── /observability/metrics (Prometheus text exposition)
  │     └── /observability/status
  └── Monitoring Endpoints (backed by reports/observability/*.json)
        ├── /monitoring/models (src/energicore/observability/model_monitoring.py)
        ├── /monitoring/drift (src/energicore/observability/data_drift.py)
        └── /monitoring/forecast-reliability (src/energicore/observability/forecast_monitoring.py)
```

## Key Architectural Decisions

1. **Isolated Prometheus `CollectorRegistry`:** `ObservabilityMetrics` creates a dedicated `CollectorRegistry()` per instance instead of mutating the global default registry. This guarantees safe multi-app instantiation during testing and prevents duplicate timeseries registration errors.
2. **TimesFM 2.5 Subprocess Isolation Preserved:** `src/energicore/forecasting/forecasting_pipeline.py` wraps the isolated TimesFM subprocess call with `traced_operation("timesfm.subprocess", ...)` and propagates `ENERGICORE_CORRELATION_ID` via environment variable, without importing `torch` and `lightgbm` in the same process on macOS `arm64`.
3. **Config-Driven Thresholds & Profiles:** All observability, monitoring, and deployment settings are externalized in `configs/observability_config.yaml`, `configs/monitoring_config.yaml`, and `configs/deployment_config.yaml`.
4. **Non-Blocking Readiness & Graceful Degradation:** Missing optional weather credentials (`weather_provider_status = "unset_location_demand_only_fallback_active"`) are surfaced in `/health/detailed` without failing readiness when core demand forecasting artifacts are present.
