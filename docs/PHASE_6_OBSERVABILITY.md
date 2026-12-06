# EnergiCore Phase 6 Observability & Monitoring Guide

## Structured JSON Logging

Configured via `src/energicore/observability/logging.py` and `configs/observability_config.yaml`:

- **Format:** Single-line JSON with `timestamp` (UTC ISO-8601), `severity`, `service`, `environment`, `logger`, `message`, and optional `trace_id` / `span_id` when an active OpenTelemetry span exists.
- **Secret Redaction:** `redact_dict()` recursively masks keys matching `api_key`, `token`, `password`, `secret`, or `authorization` with `***REDACTED***`.
- **Handler Safety:** `configure_structured_logging()` clears existing handlers on the `energicore` logger and sets `propagate = False` to prevent duplicate log lines.

## Distributed Tracing (OpenTelemetry)

Configured via `src/energicore/observability/tracing.py`:

- Uses `opentelemetry-sdk` `TracerProvider` with `Resource` metadata (`service.name`, `service.version`, `deployment.environment`).
- `ObservabilityMiddleware` creates `http.request` spans with `http.request.method`, `http.route`, and `http.response.status_code`.
- `traced_operation()` instruments forecasting execution (`/energy/forecast/uncertainty`) and the isolated TimesFM subprocess (`timesfm.subprocess`).

## Prometheus Metrics

Exposed at `GET /observability/metrics` via `ObservabilityMetrics` (`src/energicore/observability/metrics.py`) with bounded-cardinality labels:

- `energicore_http_requests_total` (`method`, `route`, `status_code`)
- `energicore_http_request_duration_seconds` (`method`, `route`)
- `energicore_http_active_requests`
- `energicore_forecast_requests_total` (`model`, `status`, `fallback_used`)
- `energicore_forecast_duration_seconds` (`model`)
- `energicore_forecast_interval_width` (`model`)

## Model, Data Drift & Forecast Reliability Monitoring

Thresholds are defined in `configs/monitoring_config.yaml` (`minimum_samples: 30`):

- **Model Monitoring (`monitor_model_performance`):** Compares recent delayed-actual MAE and WAPE against validation baselines (`mae_degradation_multiplier: 1.50`, `wape_degradation_multiplier: 1.50`, `bias_warning_pct_of_mean: 5.0`). Classifies each model as `HEALTHY`, `WARNING`, `DEGRADED`, or `INSUFFICIENT_DATA`.
- **Data Drift (`detect_feature_drift`):** Computes quantile-binned Population Stability Index (`psi_bins: 10`, `psi_warning_threshold: 0.10`, `psi_drift_threshold: 0.25`) and two-sample Kolmogorov-Smirnov tests (`ks_alpha: 0.01`) against the `train` split reference distribution. Handles constant references (`CONSTANT_REFERENCE`) and small samples (`INSUFFICIENT_DATA`) safely.
- **Forecast Reliability (`assess_forecast_reliability`):** Evaluates Phase 5 conformal prediction calibration artifacts and empirical PICP against `nominal_coverage: 0.90` (`max_coverage_error_warning: 0.10`, `max_coverage_error_degraded: 0.20`).
