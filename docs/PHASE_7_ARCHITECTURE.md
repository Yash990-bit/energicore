# EnergiCore Phase 7 Architecture

## Overview

Phase 7 establishes an independent external validation, cross-dataset benchmarking, robustness stress-testing, and decision-support evaluation layer on top of Phases 1–6 (`main` @ `7ec7bd7`) without altering Phase 1–5 model configurations, conformal methodology, or TimesFM subprocess isolation.

## Component Architecture

1. **External Dataset Adapters (`src/energicore/data/external/`):**
   - `base.py`: Canonical schema (`timestamp`, `series_id`, `demand`, `frequency`, `unit`, `source`), `DatasetManifest`, and SHA-256 checksum utilities.
   - `validation.py`: UTC timestamp normalization, explicit gap exposure without silent interpolation, duplicate handling, invalid/negative masking, and explicit power-mean vs energy-sum hourly resampling.
   - `opsd.py` & `eia930.py`: Adapters for Open Power System Data (OPSD `2020-10-06`) and U.S. EIA-930 (`EIA930_BALANCE`).
   - `registry.py`: Config-driven adapter factory backed by `configs/external_datasets.yaml`.

2. **Cross-Dataset, Robustness & Decision-Support Evaluation (`src/energicore/evaluation/`):**
   - `external_validation.py`: Non-overlapping 4-way chronological splits (`Train -> Validation -> Calibration -> Test` with 24h horizon gaps), scale-free metrics (`MASE`, `RMSSE`), regime/time breakdowns, and circular block bootstrap.
   - `robustness.py`: Controlled stress perturbations (`SIMULATED_STRESS_TEST`), explicitly separated from natural distribution shifts.
   - `peak_evaluation.py`: Train-fitted peak thresholds, magnitude/timing MAE, precision/recall/F1, and alert lead-time / deduplication evaluation.
   - `decision_support.py`: Deterministic Scenarios A–E (`deterministic_decision_support_simulation`) with 9 transparent per-dimension checks and zero autonomous grid control.
   - `experiment_manifest.py`: Reproducible JSON experiment manifests.

3. **Observability & Read-Only API Integration:**
   - `src/energicore/observability/metrics.py`: Bounded-cardinality offline validation counters and histograms (`energicore_external_validation_runs_total`, `energicore_external_validation_duration_seconds`).
   - `src/energicore/api/app.py`: Read-only `/validation/status`, `/validation/datasets`, `/validation/summary`, `/validation/robustness`, `/validation/reliability`, and `/validation/peak-performance` endpoints serving `reports/phase_7/*.json`.
