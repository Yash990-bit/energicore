# EnergiCore Phase 8 Forecast Execution Orchestration

Implemented in `src/energicore/operations/orchestration.py`.

- **Lifecycle:** `QUEUED -> RUNNING -> COMPLETED / FAILED / CANCELLED`.
- **Provenance:** Each `ForecastRunRecord` captures `run_id`, `run_key`, `dataset_id`, `model_id`, `model_version`, `data_snapshot_id`, `forecast_origin`, `horizon`, `trigger_mode` (`manual` or `scheduled`), `config_hash`, `git_commit`, `duration_seconds`, and `output_artifact_path`.
- **Duplicate Protection:** `queue_run` rejects duplicate `QUEUED` or `RUNNING` executions for the same `run_key` (`DuplicateRunError`, HTTP `409` in API).
- **Strict Output Validation:** `execute_run` validates forecast shape, timestamps, and finiteness via `validate_forecast_df` before marking `COMPLETED`.
