# EnergiCore Phase 9.0 — Repository Discovery & Baseline Audit

## 1. Baseline Git & Test State

- **Branch:** `main`
- **HEAD Commit:** `e1196c2` (`Phase 8: Add production operations, atomic state persistence, orchestration, model registry, fallback policy, and human-review APIs`)
- **Working Tree:** Clean (`git status --short` empty, `git diff --stat` empty).
- **Baseline Regression Suite:** `.venv/bin/pytest --cov=energicore --cov-report=term-missing` exited `0`: **111 passed, 0 failed** in `39.49s`, **88%** coverage (`5,216` statements, `624` missed).

---

## 2. Existing Interfaces & Contracts to Preserve

1. **Forecasting (`src/energicore/forecasting/`):**
   - `BaseForecaster` (`predict_horizon`, `validate_forecast_df`, `FORECAST_COLUMNS`).
   - `DirectLightGBMForecaster`, `NaiveForecaster`, `SeasonalNaiveForecaster`, `MovingAverageForecaster`, and isolated `TimesFMForecaster` subprocess (`timesfm_model.py`).
2. **Phase 4 Telemetry Schema (`src/energicore/operations/telemetry_schema.py`):**
   - `FacilityTelemetryRecord` and `validate_telemetry_dataframe` — must remain intact and backward-compatible for `tests/test_telemetry_and_api.py`.
3. **Phase 7 External Validation & Phase 8 Operations:**
   - `src/energicore/data/external/validation.py`, `src/energicore/operations/{ingestion,orchestration,model_registry,drift_monitor,fallback_policy,decision_review,state_store}.py`, and all `/ops/*`, `/validation/*`, `/health/*`, `/observability/*`, `/monitoring/*`, `/energy/*` endpoints.

---

## 3. Architectural Findings & Conflicts

- **Grid vs. Facility Separation:** Existing UCI/OPSD/EIA-930 datasets represent consumer-aggregate (`kWh`) or transmission/BA grid (`MW`) loads. Phase 9 must keep data-center facility telemetry (`facility_power_kw`, `it_power_kw`, `cooling_power_kw`, `pue`) strictly separated from grid-level datasets.
- **No Real 600 MW Dataset:** No live 600 MW data-center facility dataset exists in the repository; any 600 MW scenario must be explicitly labelled `SIMULATED SCENARIO` and documented in `docs/PHASE_9_600MW_SCOPE_AND_LIMITATIONS.md`.
- **Single-Host State & Deferred Docker:** Phase 8 atomic JSON persistence is single-node (`RLock` + `flock`), and live Docker Compose runtime remains `DEFERRED`.

---

## 4. Phase 9 Implementation Plan (Stages 9.1 – 9.10)

1. **Stage 9.1–9.3 (`src/energicore/telemetry/`):** Versioned telemetry schemas (`ITTelemetry`, `CoolingTelemetry`, `FacilityTelemetry`, `GridContextTelemetry`), strict/permissive validators, CSV & explicitly-labelled synthetic adapters, UTC timestamp alignment (`1min`, `5min`, `15min`, `1h`), DST/duplicate/missingness handling, and data-quality reports.
2. **Stage 9.4 (`src/energicore/telemetry/features.py`):** Causal workload-aware features (CPU/GPU utilization, active jobs, IT/cooling/facility power, PUE consistency check `facility_power_kw / it_power_kw` with zero-denominator rejection, ambient temp, humidity, lagged/rolling power, calendar, workload transition indicators).
3. **Stage 9.5–9.7 (`src/energicore/telemetry/forecasting.py`, `evaluation.py`, `docs/PHASE_9_600MW_SCOPE_AND_LIMITATIONS.md`):** Multi-horizon (`1h`, `6h`, `12h`, `24h`) workload-aware LightGBM vs persistence/seasonal/demand-only LightGBM/isolated TimesFM evaluation across workload regimes (`low`, `medium`, `high`, `gpu_intensive`, `cooling_intensive`, `workload_transition`) with chronological splits and explicit `NOT EVALUATED` handling when sample counts are insufficient.
4. **Stage 9.8–9.10 (`src/energicore/api/`, `tests/`, `docs/`):** Phase 8 operational integration (orchestration, provenance, bounded Prometheus metrics, `/telemetry/*` typed Pydantic endpoints), comprehensive tests, and `docs/PHASE_9_FINAL_REPORT.md` (all changes unstaged/uncommitted).
