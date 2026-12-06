# EnergiCore Phase 8.0 — Repository & Architecture Audit

## 1. Current Git State

- **Branch:** `main`
- **HEAD Commit:** `5f4543f` (`Phase 7: Add external validation, robustness stress testing, uncertainty calibration, and decision-support evaluation`)
- **Remote Tracking:** `main` is synced with `origin/main` (`5f4543f`).
- **Working Tree:** Clean (`git status --short` empty, `git diff --stat` empty).
- **Latest Verified Test Baseline:** `93 passed, 0 failed`, `87%` coverage (`4,332` statements, `578` missed).

---

## 2. Existing Reusable Components (Phases 1–7)

| Area | Existing Modules & Artifacts | Reuse Role in Phase 8 |
| --- | --- | --- |
| **External Data & Validation** | `src/energicore/data/external/{base,opsd,eia930,registry,validation}.py` | Reuse canonical schema, UTC/DST normalization, non-interpolation policy, SHA-256 manifests |
| **Forecasting & Isolation** | `src/energicore/forecasting/{base,lightgbm_model,naive,seasonal_naive,moving_average,prediction,timesfm_model}.py` | Reuse `BaseForecaster`, `validate_forecast_df`, and isolated TimesFM subprocess |
| **Uncertainty & Risk** | `src/energicore/uncertainty/{calibration,conformal,prediction_intervals,risk_assessment,schemas}.py` | Reuse horizon-specific conformal intervals and calibration artifacts |
| **Operations & Alerts** | `src/energicore/operations/{peak_load,anomaly_detection,alert_engine,forecast_deviation,intelligence_engine}.py` | Reuse `AlertEngine` lifecycle, `fit_peak_thresholds`, `predict_24h_peak` |
| **Evaluation & Manifests** | `src/energicore/evaluation/{backtesting,metrics,external_validation,peak_evaluation,robustness,decision_support,experiment_manifest}.py` | Reuse `ExperimentManifest`, `compute_mase`/`compute_rmsse`, `paired_block_bootstrap` |
| **Observability & API** | `src/energicore/observability/{config,logging,metrics,middleware,tracing,health,data_drift,model_monitoring,forecast_monitoring}.py`, `src/energicore/api/app.py` | Reuse `ObservabilityMetrics` (isolated `CollectorRegistry`), `traced_operation`, `StructuredJsonFormatter`, FastAPI app & `/validation/*` routes |
| **Deployment Configs** | `Dockerfile`, `docker-compose.yml`, `monitoring/{prometheus,grafana}/` | Extend with operational endpoints, health/resource checks, and CI checks |

---

## 3. Components Requiring Extension

1. **`src/energicore/api/app.py`:** Extend with typed Pydantic request/response schemas and endpoints for ingestion status, forecast orchestration (`POST /ops/forecasts/run`, `GET /ops/forecasts/runs`), model registry (`/ops/models/*`), drift/fallback events, forecast quality, and human-in-the-loop decision review (`/ops/decisions/*`), while preserving all Phase 1–7 `/energy/*`, `/health/*`, `/observability/*`, `/monitoring/*`, and `/validation/*` routes.
2. **`src/energicore/observability/metrics.py`:** Add bounded-cardinality operational counters/gauges/histograms for ingestion status, active forecast runs, fallback executions, and drift events (never using `run_id`, timestamps, or file paths as labels).
3. **`src/energicore/evaluation/decision_support.py`:** Extend from stateless simulation to an auditable human-in-the-loop review workflow (acknowledgement, operator notes, approve/reject status, persisted audit trail).

---

## 4. Missing Production Capabilities (Phase 8 Gaps)

1. **Workstream A (Production Ingestion & Freshness):** No stateful ingestion contract tracking `INGESTION_SUCCESS` / `INGESTION_PARTIAL` / `INGESTION_REJECTED` / `INGESTION_STALE` / `INGESTION_FAILED`, freshness/staleness SLA checks, or auditable ingestion ledger.
2. **Workstream B (Forecast Execution Orchestration):** No run lifecycle (`QUEUED -> RUNNING -> COMPLETED / FAILED / CANCELLED`), duplicate-run concurrency lock, config/git provenance record per run, or persistent run store.
3. **Workstream C (Model Versioning & Registry):** `models/metadata/model_registry.json` is currently a static Phase 2 experiment summary snapshot, not a lifecycle registry supporting `EXPERIMENTAL / VALIDATED / PRODUCTION_CANDIDATE / ACTIVE / DEPRECATED / DISABLED` and human-approved promotion.
4. **Workstream D & E (Operational Quality, Drift & Fallback):** Drift/monitoring helpers exist as stateless functions without a persistent drift-event store, severity escalation (`NORMAL / WARNING / DRIFT_DETECTED / CRITICAL`), or configured policy-driven fallback hierarchy (Workstream F).
5. **Workstream G & H (Uncertainty Communication & Operator Review):** No persistent operator review/acknowledgement audit log separating recommendations from actions.
6. **Workstream I, J, K (API, Dashboard & CI):** No `.github/workflows/` CI pipeline or automated lint/format/security-config checks; Docker Compose runtime remains `DEFERRED` locally.

---

## 5. Architectural Conflicts, Technical Debt & Non-Breakage Boundaries

- **TimesFM Subprocess Isolation:** `lightgbm` and `torch`/`timesfm` must never be imported in the same process on macOS `arm64`. Phase 8 orchestration and fallback policies must preserve subprocess execution for `timesfm_2p5_200m`.
- **Single-Process Lightweight Storage:** Avoid heavy external dependencies (no Celery/Redis/MLflow/Kubernetes). Use lightweight file-backed JSON/SQLite state stores in `data/operations/` (gitignored for runtime state, with clean test isolation via `tmp_path`).
- **Non-Breakage Guarantee:** All 93 existing tests and Phase 1–7 artifacts (`reports/phase_7/`, `models/metadata/uncertainty/`, `data/predictions/`, `reports/observability/`) must remain untouched and passing.
- **Docker Runtime Limitation:** Local Docker CLI lacks `docker compose` plugin; runtime container validation remains `DEFERRED` unless available.

---

## 6. Proposed Phase 8 Subphase Plan (8.1 – 8.9)

- **Phase 8.1:** Production Data Ingestion & Freshness Contracts (`src/energicore/operations/ingestion.py` + tests)
- **Phase 8.2:** Forecast Execution Orchestration & Run Lifecycle (`src/energicore/operations/orchestration.py` + tests)
- **Phase 8.3:** Model Versioning, Registry & Controlled Promotion (`src/energicore/operations/model_registry.py` + tests)
- **Phase 8.4 & 8.5:** Operational Quality, Drift Events & Policy-Driven Safe Fallback (`src/energicore/operations/fallback_policy.py`, `drift_monitor.py` + tests)
- **Phase 8.6:** Uncertainty Communication & Auditable Human-in-the-Loop Review (`src/energicore/operations/decision_review.py` + tests)
- **Phase 8.7:** FastAPI Operational Endpoints (Pydantic schemas, pagination, read/write separation) & Grafana Dashboard Extension
- **Phase 8.8:** Deployment, Security Review & CI Workflow (`.github/workflows/ci.yml`, `pyproject.toml` dev tools)
- **Phase 8.9:** Full Regression Suite, Complete Phase 8 Documentation (`docs/PHASE_8_*.md`), & Final Acceptance Audit (unstaged/uncommitted until approved).
